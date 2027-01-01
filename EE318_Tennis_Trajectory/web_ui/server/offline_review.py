"""Offline TrackNet 2D review, bounce-aware 3D reconstruction, and persisted job manager.

Separates three immutable artifact layers per recorded clip under `web_ui/recordings/<clip_id>/`:
1. `mono_realtime.json`   — live MonoBallTracker 2D observations & causal async predictions
2. `tracknet_review.json` — offline TrackNet gray-model 2D review, comparison & acceptance rules
3. `offline_3d.json`      — hindsight gravity-constrained 3D reconstruction (segmented across breaks/bounces)

All records remain traceable to the original frame index and monotonic capture timestamp.
"""
from __future__ import annotations

import json
import math
import os
import queue
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


# Canonical persisted review lifecycle states
class ReviewState:
    RECORDING = "RECORDING"
    SAVING = "SAVING"
    PENDING_REVIEW = "PENDING_REVIEW"
    TRACKNET_REVIEWING = "TRACKNET_REVIEWING"
    RECONSTRUCTING_3D = "RECONSTRUCTING_3D"
    READY = "READY"
    FAILED = "FAILED"
    UNREVIEWED = "UNREVIEWED"


STATE_LABELS = {
    ReviewState.RECORDING: "录制中",
    ReviewState.SAVING: "保存中",
    ReviewState.PENDING_REVIEW: "等待复核",
    ReviewState.TRACKNET_REVIEWING: "TrackNet 复核中",
    ReviewState.RECONSTRUCTING_3D: "三维重算中",
    ReviewState.READY: "可回看",
    ReviewState.FAILED: "复核失败",
    ReviewState.UNREVIEWED: "未复核",
}

ACTIVE_STATES = {
    ReviewState.RECORDING,
    ReviewState.SAVING,
    ReviewState.PENDING_REVIEW,
    ReviewState.TRACKNET_REVIEWING,
    ReviewState.RECONSTRUCTING_3D,
}

RETRYABLE_STATES = {
    ReviewState.FAILED,
    ReviewState.UNREVIEWED,
    ReviewState.READY,
}

DEFAULT_GRAY_MODEL_REL = Path("TrackNet_Training/exps/public_gray_base/tracknet_public_gray.onnx")
BALL_RADIUS_M = 0.0335  # Standard tennis ball radius (6.7 cm diameter -> center height at ground contact)


def _huber_sqrt_weights(residuals: np.ndarray, delta: float = 8.0) -> np.ndarray:
    """Return sqrt(w_i) weights for IRLS Huber loss so isolated 2D outliers don't skew 3D fits."""
    abs_r = np.abs(residuals)
    w = np.ones_like(abs_r)
    mask = abs_r > float(delta)
    if np.any(mask):
        w[mask] = np.sqrt(float(delta) / np.maximum(abs_r[mask], 1e-9))
    return w


def fit_bounce_anchored_ballistic(
    timestamps: Sequence[float],
    pixels_uv: Sequence[Tuple[float, float]],
    camera,
    t_anchor: float,
    p_anchor: Sequence[float],
    v_prior: Optional[Sequence[float]] = None,
    gravity: float = 9.81,
    ground_y: float = BALL_RADIUS_M,
    sigma_pos_m: Tuple[float, float, float] = (0.025, 0.015, 0.025),
    v_fade_span_s: float = 0.18,
    max_reproj_rmse_px: float = 25.0,
    allow_negative_tau: bool = False,
) -> Optional[Dict[str, Any]]:
    """Levenberg-Marquardt ballistic fit anchored softly at a known contact point.

    Models free flight p(t) = p0 + v0*(t - t_anchor) + 0.5*g*(t - t_anchor)^2
    with a soft prior p0 ~ N(p_anchor, sigma_pos_m) and optional decaying velocity prior
    for very short live post-bounce windows. Supports both post-bounce (tau > 0) and
    pre-bounce (tau < 0 when allow_negative_tau=True). Never forces one parabola across impact.
    """
    ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    uv = np.asarray(pixels_uv, dtype=np.float64).reshape(-1, 2)
    if len(ts) < 2 or len(ts) != len(uv):
        return None
    if not (np.all(np.isfinite(ts)) and np.all(np.isfinite(uv))):
        return None

    tau = ts - float(t_anchor)
    if not allow_negative_tau and np.any(tau <= 0.0):
        return None
    if allow_negative_tau and float(np.max(np.abs(tau))) < 1e-4:
        return None
    span = float(np.max(np.abs(tau)))
    p_anc = np.asarray(p_anchor, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(p_anc)):
        return None

    g_vec = np.array([0.0, -float(gravity), 0.0], dtype=np.float64)
    uv_ideal = camera.undistort_to_pixels(uv)

    if v_prior is not None and np.all(np.isfinite(v_prior)):
        v_init = np.asarray(v_prior, dtype=np.float64).reshape(3).copy()
        v_pri_arr = v_init.copy()
    else:
        rays = camera.observations_to_rays(ts, uv)
        A = np.zeros((3 * len(ts), 3), dtype=np.float64)
        b = np.zeros(3 * len(ts), dtype=np.float64)
        eye3 = np.eye(3, dtype=np.float64)
        for i, ray in enumerate(rays):
            d = np.asarray(ray.direction_world, dtype=np.float64)
            P = eye3 - np.outer(d, d)
            A[3 * i : 3 * i + 3] = tau[i] * P
            b[3 * i : 3 * i + 3] = P @ (
                np.asarray(ray.origin_world, dtype=np.float64) - p_anc - 0.5 * g_vec * (tau[i] ** 2)
            )
        v_init, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        if not np.all(np.isfinite(v_init)) or float(np.linalg.norm(v_init)) > 40.0:
            v_init = np.array([1.0, 3.0 if tau[-1] > 0 else -3.0, 0.0], dtype=np.float64)
        v_pri_arr = None

    x = np.concatenate([p_anc, v_init])
    w_p = 2.0 / np.asarray(sigma_pos_m, dtype=np.float64)
    if v_pri_arr is not None and v_fade_span_s > 0.0:
        fade = max(0.0, 1.0 - span / float(v_fade_span_s))
        w_v = (2.0 * fade) / np.array([1.0, 1.2, 1.0], dtype=np.float64)
    else:
        w_v = np.zeros(3, dtype=np.float64)

    lam = 1e-2
    n_obs = len(ts)
    for _ in range(35):
        p0, v0 = x[:3], x[3:]
        pts3 = p0 + np.outer(tau, v0) + 0.5 * np.outer(tau ** 2, g_vec)
        pts_c = (camera.R @ pts3.T).T + camera.t
        zc = pts_c[:, 2]
        if np.any(zc <= 0.05) or not np.all(np.isfinite(pts_c)):
            return None

        r_pix_raw = np.empty(2 * n_obs, dtype=np.float64)
        r_pix_raw[0::2] = camera.fx * (pts_c[:, 0] / zc) + camera.cx - uv_ideal[:, 0]
        r_pix_raw[1::2] = camera.fy * (pts_c[:, 1] / zc) + camera.cy - uv_ideal[:, 1]
        hw = _huber_sqrt_weights(r_pix_raw, delta=10.0)
        r_pix = r_pix_raw * hw
        r_p = (p0 - p_anc) * w_p
        r_v = ((v0 - v_pri_arr) * w_v) if v_pri_arr is not None else np.zeros(3, dtype=np.float64)
        r_all = np.concatenate([r_pix, r_p, r_v])

        J = np.zeros((2 * n_obs + 6, 6), dtype=np.float64)
        for i in range(n_obs):
            xi, yi, zi = pts_c[i]
            du = np.array([camera.fx / zi, 0.0, -camera.fx * xi / (zi * zi)], dtype=np.float64) @ camera.R
            dv = np.array([0.0, camera.fy / zi, -camera.fy * yi / (zi * zi)], dtype=np.float64) @ camera.R
            J[2 * i, :3] = du * hw[2 * i]
            J[2 * i, 3:] = (tau[i] * du) * hw[2 * i]
            J[2 * i + 1, :3] = dv * hw[2 * i + 1]
            J[2 * i + 1, 3:] = (tau[i] * dv) * hw[2 * i + 1]
        J[2 * n_obs : 2 * n_obs + 3, :3] = np.diag(w_p)
        J[2 * n_obs + 3 :, 3:] = np.diag(w_v)

        JTJ = J.T @ J
        diag = np.maximum(np.diag(JTJ), 1e-6)
        try:
            step = -np.linalg.solve(JTJ + lam * np.diag(diag), J.T @ r_all)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(step)):
            return None
        x_new = x + step
        p_new, v_new = x_new[:3], x_new[3:]
        pts_new = p_new + np.outer(tau, v_new) + 0.5 * np.outer(tau ** 2, g_vec)
        pts_c_new = (camera.R @ pts_new.T).T + camera.t
        if np.any(pts_c_new[:, 2] <= 0.05):
            lam *= 10.0
            continue
        r_pix_new = np.empty(2 * n_obs, dtype=np.float64)
        r_pix_new[0::2] = camera.fx * (pts_c_new[:, 0] / pts_c_new[:, 2]) + camera.cx - uv_ideal[:, 0]
        r_pix_new[1::2] = camera.fy * (pts_c_new[:, 1] / pts_c_new[:, 2]) + camera.cy - uv_ideal[:, 1]
        r_pix_new = r_pix_new * hw
        r_p_new = (p_new - p_anc) * w_p
        r_v_new = ((v_new - v_pri_arr) * w_v) if v_pri_arr is not None else np.zeros(3, dtype=np.float64)
        cost_old = float(np.dot(r_all, r_all))
        cost_new = float(np.dot(r_pix_new, r_pix_new) + np.dot(r_p_new, r_p_new) + np.dot(r_v_new, r_v_new))
        if cost_new <= cost_old:
            x = x_new
            lam = max(1e-6, lam * 0.5)
            if float(np.linalg.norm(step)) < 1e-7:
                break
        else:
            lam *= 5.0

    p0_opt = x[:3].copy()
    v0_opt = x[3:].copy()
    if float(np.linalg.norm(v0_opt)) > 45.0:
        return None
    pts_opt = p0_opt + np.outer(tau, v0_opt) + 0.5 * np.outer(tau ** 2, g_vec)
    pts_c_opt = (camera.R @ pts_opt.T).T + camera.t
    if np.any(pts_c_opt[:, 2] <= 0.05) or np.any(pts_c_opt[:, 2] > 200.0):
        return None
    proj = camera.project_points(pts_opt)
    errs = np.linalg.norm(proj - uv, axis=1)
    reproj_rmse_px = float(np.sqrt(np.mean(errs ** 2)))
    if not math.isfinite(reproj_rmse_px) or reproj_rmse_px > float(max_reproj_rmse_px):
        return None

    disc = float(v0_opt[1] ** 2 + 2.0 * float(gravity) * (p0_opt[1] - float(ground_y)))
    landing_time: Optional[float] = None
    landing_point: Optional[np.ndarray] = None
    landing_velocity: Optional[np.ndarray] = None
    if allow_negative_tau and np.all(tau <= 0.0):
        # Pre-bounce anchored at landing instant t_anchor
        landing_time = float(t_anchor)
        landing_point = p0_opt.copy()
        landing_velocity = v0_opt.copy()
    elif disc > 0.0:
        dt_land = float((v0_opt[1] + math.sqrt(disc)) / float(gravity))
        if 0.0 < dt_land <= 15.0:
            landing_time = float(t_anchor) + dt_land
            landing_point = p0_opt + v0_opt * dt_land + 0.5 * g_vec * (dt_land ** 2)
            landing_velocity = v0_opt + g_vec * dt_land

    def _pos_at(t_q: float) -> np.ndarray:
        dt_q = float(t_q) - float(t_anchor)
        return p0_opt + v0_opt * dt_q + 0.5 * g_vec * (dt_q ** 2)

    def _vel_at(t_q: float) -> np.ndarray:
        dt_q = float(t_q) - float(t_anchor)
        return v0_opt + g_vec * dt_q

    return {
        "success": True,
        "status": "OK_BOUNCE_ANCHORED",
        "t_ref": float(t_anchor),
        "p0_world": p0_opt,
        "v0_world": v0_opt,
        "reproj_rmse_px": reproj_rmse_px,
        "landing_time": landing_time,
        "landing_point": landing_point,
        "landing_velocity": landing_velocity,
        "position_at": _pos_at,
        "velocity_at": _vel_at,
    }


def fit_ground_roll_segment(
    timestamps: Sequence[float],
    pixels_uv: Sequence[Tuple[float, float]],
    camera,
    ground_y: float = BALL_RADIUS_M,
    start_anchor_pt: Optional[Sequence[float]] = None,
    start_anchor_t: Optional[float] = None,
    max_reproj_rmse_px: float = 6.5,
    max_speed_mps: float = 8.0,
    max_accel_mps2: float = 4.5,
    min_time_span_s: float = 0.15,
) -> Optional[Dict[str, Any]]:
    """Fit a ball rolling smoothly on the calibrated floor plane Y = ground_y.

    Uses ray-ground intersections + constant-deceleration floor kinematics (X(t), Z(t))
    refined by 2D pixel reprojection error. Strictly gated against airborne arcs (which
    produce large apparent horizontal acceleration or high reprojection error on Y=R).
    """
    from src.camera_geometry import ray_ground_intersection

    ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    uv = np.asarray(pixels_uv, dtype=np.float64).reshape(-1, 2)
    if len(ts) < 5 or len(ts) != len(uv):
        return None
    if not (np.all(np.isfinite(ts)) and np.all(np.isfinite(uv))):
        return None
    if float(ts[-1] - ts[0]) < float(min_time_span_s):
        return None

    gnd_pts = []
    for i in range(len(ts)):
        ray = camera.pixel_to_ray(float(uv[i, 0]), float(uv[i, 1]))
        pt = ray_ground_intersection(ray.origin_world, ray.direction_world, ground_y=ground_y)
        if pt is None:
            return None
        arr = np.asarray(pt, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(arr)):
            return None
        cam_pt = camera.world_to_camera(arr).reshape(3)
        if float(cam_pt[2]) <= 0.10 or float(cam_pt[2]) > 30.0:
            return None
        if abs(float(arr[0])) > 6.5 or float(arr[2]) < -0.25 or float(arr[2]) > 8.5:
            return None
        gnd_pts.append(arr)

    pts = np.asarray(gnd_pts, dtype=np.float64)
    t_ref = float(start_anchor_t) if start_anchor_t is not None else float(ts[0])
    tau = ts - t_ref
    A = np.column_stack([np.ones_like(tau), tau, 0.5 * (tau ** 2)])
    cx, _, _, _ = np.linalg.lstsq(A, pts[:, 0], rcond=None)
    cz, _, _, _ = np.linalg.lstsq(A, pts[:, 2], rcond=None)

    # Optional light start-anchor blend if preceding bounce point is nearby (< 0.35 m)
    if start_anchor_pt is not None:
        anc = np.asarray(start_anchor_pt, dtype=np.float64).reshape(3)
        if np.all(np.isfinite(anc)) and math.hypot(cx[0] - anc[0], cz[0] - anc[2]) < 0.35:
            w_a = 1.5
            A_aug = np.vstack([A, np.array([[w_a, 0.0, 0.0]])])
            bx_aug = np.append(pts[:, 0], w_a * anc[0])
            bz_aug = np.append(pts[:, 2], w_a * anc[2])
            cx, _, _, _ = np.linalg.lstsq(A_aug, bx_aug, rcond=None)
            cz, _, _, _ = np.linalg.lstsq(A_aug, bz_aug, rcond=None)

    # Physical plausibility gates: rolling ball has moderate speed and small friction accel
    v0_speed = math.hypot(float(cx[1]), float(cz[1]))
    v1_speed = math.hypot(float(cx[1] + cx[2] * tau[-1]), float(cz[1] + cz[2] * tau[-1]))
    accel_mag = math.hypot(float(cx[2]), float(cz[2]))
    if max(v0_speed, v1_speed) > float(max_speed_mps) or accel_mag > float(max_accel_mps2):
        return None

    fit_pts = np.column_stack([A @ cx, np.full_like(tau, float(ground_y)), A @ cz])
    pts_c = (camera.R @ fit_pts.T).T + camera.t
    if np.any(pts_c[:, 2] <= 0.08):
        return None
    proj = camera.project_points(fit_pts)
    errs = np.linalg.norm(proj - uv, axis=1)
    reproj_rmse_px = float(np.sqrt(np.mean(errs ** 2)))
    if not math.isfinite(reproj_rmse_px) or reproj_rmse_px > float(max_reproj_rmse_px):
        return None

    cx_c = cx.copy()
    cz_c = cz.copy()
    gy = float(ground_y)

    def _pos_at(t_q: float) -> np.ndarray:
        dt_q = float(t_q) - t_ref
        return np.array([
            cx_c[0] + cx_c[1] * dt_q + 0.5 * cx_c[2] * (dt_q ** 2),
            gy,
            cz_c[0] + cz_c[1] * dt_q + 0.5 * cz_c[2] * (dt_q ** 2),
        ], dtype=np.float64)

    def _vel_at(t_q: float) -> np.ndarray:
        dt_q = float(t_q) - t_ref
        return np.array([
            cx_c[1] + cx_c[2] * dt_q,
            0.0,
            cz_c[1] + cz_c[2] * dt_q,
        ], dtype=np.float64)

    return {
        "success": True,
        "status": "OK_GROUND_ROLL",
        "is_ground_roll": True,
        "t_ref": t_ref,
        "reproj_rmse_px": reproj_rmse_px,
        "landing_time": None,
        "landing_point": fit_pts[-1].copy(),
        "position_at": _pos_at,
        "velocity_at": _vel_at,
    }


def fit_coupled_ballistic_chain(
    chain_segments: List[Dict[str, Any]],
    junctions: List[Dict[str, Any]],
    camera,
    fitter,
    gravity: float = 9.81,
    ground_y: float = BALL_RADIUS_M,
    max_reproj_rmse_px: float = 25.0,
) -> Optional[Dict[str, Any]]:
    """Jointly optimize a connected multi-segment ballistic throw under gravity + contact continuity.

    Each segment s in [0..M-1] has 6 parameters (p_s, v_s) at its reference time t_ref[s].
    Each junction j in [0..M-2] connects segment j and segment j+1 at time t_j:
      - GROUND_BOUNCE_CUSP: shared 3D contact point on Y = ground_y + bounce-frame pixel observation.
      - WALL_BOUNCE_CUSP:   shared 3D wall contact point + wall-frame pixel observation.
      - GROUND_BOUNCE_GAP:  shared 3D floor contact point on Y = ground_y at estimated in-gap time t_j.
      - WALL_BOUNCE_GAP:    shared 3D wall contact point at estimated in-gap time t_j.

    Eliminates depth drift on short pre-bounce / ground-to-wall / post-gap segments and produces
    physically continuous trajectories (< 1-2 cm across impacts).
    """
    from src.camera_geometry import ray_ground_intersection

    m = len(chain_segments)
    if m < 2 or len(junctions) != m - 1:
        return None

    g_vec = np.array([0.0, -float(gravity), 0.0], dtype=np.float64)

    # Precompute pixel arrays & ray-ground intersections for ground-bounce junctions
    seg_ts: List[np.ndarray] = []
    seg_uv: List[np.ndarray] = []
    seg_uv_ideal: List[np.ndarray] = []
    seg_tref: List[float] = []
    for s_idx, seg in enumerate(chain_segments):
        obs = seg["observations"]
        ts_arr = np.array([o[1] for o in obs], dtype=np.float64)
        uv_arr = np.array([(o[2], o[3]) for o in obs], dtype=np.float64)
        seg_ts.append(ts_arr)
        seg_uv.append(uv_arr)
        seg_uv_ideal.append(camera.undistort_to_pixels(uv_arr))
        if s_idx > 0 and junctions[s_idx - 1].get("t_j") is not None:
            seg_tref.append(float(junctions[s_idx - 1]["t_j"]))
        else:
            seg_tref.append(float(ts_arr[0]))

    junc_gnd_pt: List[Optional[np.ndarray]] = [None] * (m - 1)
    junc_uv_ideal: List[Optional[np.ndarray]] = [None] * (m - 1)
    junc_t: List[float] = []
    for j_idx, jc in enumerate(junctions):
        t_j = float(jc["t_j"])
        junc_t.append(t_j)
        uv_j = jc.get("uv")
        if uv_j is not None:
            uv_arr = np.array([[float(uv_j[0]), float(uv_j[1])]], dtype=np.float64)
            junc_uv_ideal[j_idx] = camera.undistort_to_pixels(uv_arr)[0]
            if jc["kind"] == "GROUND_BOUNCE_CUSP":
                ray_j = camera.pixel_to_ray(float(uv_j[0]), float(uv_j[1]))
                cand = ray_ground_intersection(ray_j.origin_world, ray_j.direction_world, ground_y=ground_y)
                if cand is not None:
                    arr = np.asarray(cand, dtype=np.float64).reshape(3)
                    if np.all(np.isfinite(arr)):
                        junc_gnd_pt[j_idx] = arr

    # Smart initialization for each segment s: (p_s, v_s) at seg_tref[s]
    init_p: List[Optional[np.ndarray]] = [None] * m
    init_v: List[Optional[np.ndarray]] = [None] * m

    def _set_from_two_pts(s_idx: int, t_a: float, p_a: np.ndarray, t_b: float, p_b: np.ndarray) -> bool:
        dt_ab = t_b - t_a
        if dt_ab <= 1e-4:
            return False
        v_a = (p_b - p_a - 0.5 * g_vec * (dt_ab ** 2)) / dt_ab
        if not np.all(np.isfinite(v_a)) or float(np.linalg.norm(v_a)) > 40.0:
            return False
        dt_r = seg_tref[s_idx] - t_a
        init_p[s_idx] = p_a + v_a * dt_r + 0.5 * g_vec * (dt_r ** 2)
        init_v[s_idx] = v_a + g_vec * dt_r
        return True

    # Pass 1: segments bounded by two known ground bounces (closed-form exact!)
    for s_idx in range(m):
        p_left = junc_gnd_pt[s_idx - 1] if s_idx > 0 else None
        p_right = junc_gnd_pt[s_idx] if s_idx < m - 1 else None
        if p_left is not None and p_right is not None:
            _set_from_two_pts(s_idx, junc_t[s_idx - 1], p_left, junc_t[s_idx], p_right)

    # Pass 2: segments with ONE known ground anchor (prefer longer segments first so wall vertices propagate)
    order_by_len = sorted(range(m), key=lambda idx: len(seg_ts[idx]), reverse=True)
    for s_idx in order_by_len:
        if init_p[s_idx] is not None:
            continue
        p_left = junc_gnd_pt[s_idx - 1] if s_idx > 0 else None
        p_right = junc_gnd_pt[s_idx] if s_idx < m - 1 else None
        res = None
        if p_right is not None and len(seg_ts[s_idx]) >= 3:
            res = fit_bounce_anchored_ballistic(
                seg_ts[s_idx], seg_uv[s_idx], camera,
                t_anchor=junc_t[s_idx], p_anchor=p_right,
                gravity=gravity, ground_y=ground_y, allow_negative_tau=True,
                max_reproj_rmse_px=40.0,
            )
        if res is None and p_left is not None and len(seg_ts[s_idx]) >= 3:
            res = fit_bounce_anchored_ballistic(
                seg_ts[s_idx], seg_uv[s_idx], camera,
                t_anchor=junc_t[s_idx - 1], p_anchor=p_left,
                gravity=gravity, ground_y=ground_y, allow_negative_tau=True,
                max_reproj_rmse_px=40.0,
            )
        if res is not None:
            init_p[s_idx] = res["position_at"](seg_tref[s_idx])
            init_v[s_idx] = res["velocity_at"](seg_tref[s_idx])

    # Pass 3: propagate wall/gap vertices from initialized neighbors to uninitialized short segments
    for _ in range(3):
        changed = False
        for s_idx in range(m):
            if init_p[s_idx] is not None:
                continue
            p_left = junc_gnd_pt[s_idx - 1] if s_idx > 0 else None
            if p_left is None and s_idx > 0 and init_p[s_idx - 1] is not None:
                dt_l = junc_t[s_idx - 1] - seg_tref[s_idx - 1]
                p_left = init_p[s_idx - 1] + init_v[s_idx - 1] * dt_l + 0.5 * g_vec * (dt_l ** 2)
                if junctions[s_idx - 1]["kind"] == "GROUND_BOUNCE_GAP":
                    p_left = np.array([p_left[0], float(ground_y), p_left[2]], dtype=np.float64)
            p_right = junc_gnd_pt[s_idx] if s_idx < m - 1 else None
            if p_right is None and s_idx < m - 1 and init_p[s_idx + 1] is not None:
                dt_r = junc_t[s_idx] - seg_tref[s_idx + 1]
                p_right = init_p[s_idx + 1] + init_v[s_idx + 1] * dt_r + 0.5 * g_vec * (dt_r ** 2)
                if junctions[s_idx]["kind"] == "GROUND_BOUNCE_GAP":
                    p_right = np.array([p_right[0], float(ground_y), p_right[2]], dtype=np.float64)

            if p_left is not None and p_right is not None:
                if _set_from_two_pts(s_idx, junc_t[s_idx - 1], p_left, junc_t[s_idx], p_right):
                    changed = True
                    continue
            if p_left is not None and len(seg_ts[s_idx]) >= 3:
                res = fit_bounce_anchored_ballistic(
                    seg_ts[s_idx], seg_uv[s_idx], camera,
                    t_anchor=junc_t[s_idx - 1], p_anchor=p_left,
                    gravity=gravity, ground_y=ground_y, allow_negative_tau=True,
                    max_reproj_rmse_px=45.0,
                )
                if res is not None:
                    init_p[s_idx] = res["position_at"](seg_tref[s_idx])
                    init_v[s_idx] = res["velocity_at"](seg_tref[s_idx])
                    changed = True
                    continue
            if p_right is not None and len(seg_ts[s_idx]) >= 3:
                res = fit_bounce_anchored_ballistic(
                    seg_ts[s_idx], seg_uv[s_idx], camera,
                    t_anchor=junc_t[s_idx], p_anchor=p_right,
                    gravity=gravity, ground_y=ground_y, allow_negative_tau=True,
                    max_reproj_rmse_px=45.0,
                )
                if res is not None:
                    init_p[s_idx] = res["position_at"](seg_tref[s_idx])
                    init_v[s_idx] = res["velocity_at"](seg_tref[s_idx])
                    changed = True
                    continue
        if not changed:
            break

    # Pass 4: any remaining uninitialized segment uses unanchored fitter
    for s_idx in range(m):
        if init_p[s_idx] is not None:
            continue
        if len(seg_ts[s_idx]) >= fitter.min_observations and (seg_ts[s_idx][-1] - seg_ts[s_idx][0]) >= fitter.min_time_span_s:
            fit = fitter.fit_from_pixels(seg_ts[s_idx], seg_uv[s_idx], camera)
            if fit.success:
                init_p[s_idx] = fit.position_at(seg_tref[s_idx])
                init_v[s_idx] = fit.velocity_at(seg_tref[s_idx])

    # Re-try Pass 3 once more in case Pass 4 unlocked a neighbor
    for s_idx in range(m):
        if init_p[s_idx] is not None:
            continue
        p_left = junc_gnd_pt[s_idx - 1] if s_idx > 0 else None
        if p_left is None and s_idx > 0 and init_p[s_idx - 1] is not None:
            dt_l = junc_t[s_idx - 1] - seg_tref[s_idx - 1]
            p_left = init_p[s_idx - 1] + init_v[s_idx - 1] * dt_l + 0.5 * g_vec * (dt_l ** 2)
        p_right = junc_gnd_pt[s_idx] if s_idx < m - 1 else None
        if p_right is None and s_idx < m - 1 and init_p[s_idx + 1] is not None:
            dt_r = junc_t[s_idx] - seg_tref[s_idx + 1]
            p_right = init_p[s_idx + 1] + init_v[s_idx + 1] * dt_r + 0.5 * g_vec * (dt_r ** 2)
        if p_left is not None and p_right is not None:
            _set_from_two_pts(s_idx, junc_t[s_idx - 1], p_left, junc_t[s_idx], p_right)
        elif p_left is not None and len(seg_ts[s_idx]) >= 2:
            res = fit_bounce_anchored_ballistic(
                seg_ts[s_idx], seg_uv[s_idx], camera,
                t_anchor=junc_t[s_idx - 1], p_anchor=p_left,
                gravity=gravity, ground_y=ground_y, allow_negative_tau=True,
                max_reproj_rmse_px=50.0,
            )
            if res is not None:
                init_p[s_idx] = res["position_at"](seg_tref[s_idx])
                init_v[s_idx] = res["velocity_at"](seg_tref[s_idx])
        elif p_right is not None and len(seg_ts[s_idx]) >= 2:
            res = fit_bounce_anchored_ballistic(
                seg_ts[s_idx], seg_uv[s_idx], camera,
                t_anchor=junc_t[s_idx], p_anchor=p_right,
                gravity=gravity, ground_y=ground_y, allow_negative_tau=True,
                max_reproj_rmse_px=50.0,
            )
            if res is not None:
                init_p[s_idx] = res["position_at"](seg_tref[s_idx])
                init_v[s_idx] = res["velocity_at"](seg_tref[s_idx])

    if any(p is None for p in init_p):
        return None

    # Refine GROUND_BOUNCE_GAP / WALL_BOUNCE_GAP timestamps from initialized trajectories
    for j_idx, jc in enumerate(junctions):
        if jc["kind"] == "GROUND_BOUNCE_GAP":
            t_lo = float(seg_ts[j_idx][-1])
            t_hi = float(seg_ts[j_idx + 1][0])
            # Solve y_left(t) = ground_y near [t_lo, t_hi]
            p_l, v_l = init_p[j_idx], init_v[j_idx]
            disc = float(v_l[1] ** 2 + 2.0 * float(gravity) * (p_l[1] - float(ground_y)))
            if disc > 0.0:
                t_land = seg_tref[j_idx] + float((v_l[1] + math.sqrt(disc)) / float(gravity))
                if t_lo - 0.01 <= t_land <= t_hi + 0.01:
                    junc_t[j_idx] = float(np.clip(t_land, t_lo + 1e-4, t_hi - 1e-4))
                    # Keep seg_tref consistent for segment j_idx + 1
                    dt_shift = junc_t[j_idx] - seg_tref[j_idx + 1]
                    init_p[j_idx + 1] = init_p[j_idx + 1] + init_v[j_idx + 1] * dt_shift + 0.5 * g_vec * (dt_shift ** 2)
                    init_v[j_idx + 1] = init_v[j_idx + 1] + g_vec * dt_shift
                    seg_tref[j_idx + 1] = junc_t[j_idx]

    # Build joint state vector x in R^(6*m)
    x = np.zeros(6 * m, dtype=np.float64)
    for s_idx in range(m):
        x[6 * s_idx : 6 * s_idx + 3] = init_p[s_idx]
        x[6 * s_idx + 3 : 6 * s_idx + 6] = init_v[s_idx]

    # Weights (in pixel-equivalent units)
    w_cont_ground = 260.0  # 1 cm gap -> 2.6 px penalty
    w_cont_wall = 220.0    # 1 cm gap -> 2.2 px penalty
    w_ground_y = 320.0     # 1 cm height error -> 3.2 px penalty
    w_junc_pix_gnd = 1.6
    w_junc_pix_wall = 1.1

    def _eval_residuals_and_jacobian(x_vec: np.ndarray, build_jac: bool = True):
        res_blocks: List[np.ndarray] = []
        jac_rows: List[Tuple[int, np.ndarray]] = []  # unused; we assemble directly into J
        total_rows = 0
        for s_idx in range(m):
            total_rows += 2 * len(seg_ts[s_idx])
        for j_idx, jc in enumerate(junctions):
            total_rows += 3  # 3D continuity
            if jc["kind"] in ("GROUND_BOUNCE_CUSP", "GROUND_BOUNCE_GAP"):
                total_rows += 2  # y_left = ground_y, y_right = ground_y
            if junc_uv_ideal[j_idx] is not None:
                total_rows += 2  # junction pixel observation

        r_out = np.zeros(total_rows, dtype=np.float64)
        J_out = np.zeros((total_rows, 6 * m), dtype=np.float64) if build_jac else None
        row = 0

        # 1. Per-segment 2D reprojection residuals (Huber-weighted)
        for s_idx in range(m):
            p_s = x_vec[6 * s_idx : 6 * s_idx + 3]
            v_s = x_vec[6 * s_idx + 3 : 6 * s_idx + 6]
            tau_s = seg_ts[s_idx] - seg_tref[s_idx]
            pts3 = p_s + np.outer(tau_s, v_s) + 0.5 * np.outer(tau_s ** 2, g_vec)
            pts_c = (camera.R @ pts3.T).T + camera.t
            zc = pts_c[:, 2]
            if np.any(zc <= 0.15) or not np.all(np.isfinite(pts_c)):
                return None, None
            n_o = len(tau_s)
            r_raw = np.empty(2 * n_o, dtype=np.float64)
            r_raw[0::2] = camera.fx * (pts_c[:, 0] / zc) + camera.cx - seg_uv_ideal[s_idx][:, 0]
            r_raw[1::2] = camera.fy * (pts_c[:, 1] / zc) + camera.cy - seg_uv_ideal[s_idx][:, 1]
            hw = _huber_sqrt_weights(r_raw, delta=8.0)
            r_out[row : row + 2 * n_o] = r_raw * hw
            if build_jac and J_out is not None:
                col = 6 * s_idx
                for i in range(n_o):
                    xi, yi, zi = pts_c[i]
                    du = np.array([camera.fx / zi, 0.0, -camera.fx * xi / (zi * zi)], dtype=np.float64) @ camera.R
                    dv = np.array([0.0, camera.fy / zi, -camera.fy * yi / (zi * zi)], dtype=np.float64) @ camera.R
                    J_out[row + 2 * i, col : col + 3] = du * hw[2 * i]
                    J_out[row + 2 * i, col + 3 : col + 6] = (tau_s[i] * du) * hw[2 * i]
                    J_out[row + 2 * i + 1, col : col + 3] = dv * hw[2 * i + 1]
                    J_out[row + 2 * i + 1, col + 3 : col + 6] = (tau_s[i] * dv) * hw[2 * i + 1]
            row += 2 * n_o

        # 2. Junction constraints
        for j_idx, jc in enumerate(junctions):
            t_j = junc_t[j_idx]
            s_l, s_r = j_idx, j_idx + 1
            p_l = x_vec[6 * s_l : 6 * s_l + 3]
            v_l = x_vec[6 * s_l + 3 : 6 * s_l + 6]
            p_r = x_vec[6 * s_r : 6 * s_r + 3]
            v_r = x_vec[6 * s_r + 3 : 6 * s_r + 6]
            dt_l = t_j - seg_tref[s_l]
            dt_r = t_j - seg_tref[s_r]
            pos_l = p_l + v_l * dt_l + 0.5 * g_vec * (dt_l ** 2)
            pos_r = p_r + v_r * dt_r + 0.5 * g_vec * (dt_r ** 2)

            is_ground = jc["kind"] in ("GROUND_BOUNCE_CUSP", "GROUND_BOUNCE_GAP")
            wc = w_cont_ground if is_ground else w_cont_wall
            r_out[row : row + 3] = wc * (pos_l - pos_r)
            if build_jac and J_out is not None:
                c_l, c_r = 6 * s_l, 6 * s_r
                J_out[row : row + 3, c_l : c_l + 3] = wc * np.eye(3)
                J_out[row : row + 3, c_l + 3 : c_l + 6] = (wc * dt_l) * np.eye(3)
                J_out[row : row + 3, c_r : c_r + 3] = -wc * np.eye(3)
                J_out[row : row + 3, c_r + 3 : c_r + 6] = (-wc * dt_r) * np.eye(3)
            row += 3

            if is_ground:
                r_out[row] = w_ground_y * (pos_l[1] - float(ground_y))
                r_out[row + 1] = w_ground_y * (pos_r[1] - float(ground_y))
                if build_jac and J_out is not None:
                    c_l, c_r = 6 * s_l, 6 * s_r
                    J_out[row, c_l + 1] = w_ground_y
                    J_out[row, c_l + 4] = w_ground_y * dt_l
                    J_out[row + 1, c_r + 1] = w_ground_y
                    J_out[row + 1, c_r + 4] = w_ground_y * dt_r
                row += 2

            uv_j_id = junc_uv_ideal[j_idx]
            if uv_j_id is not None:
                pos_mid = 0.5 * (pos_l + pos_r)
                pt_c = (camera.R @ pos_mid) + camera.t
                if pt_c[2] <= 0.05 or not np.all(np.isfinite(pt_c)):
                    return None, None
                wp = w_junc_pix_gnd if is_ground else w_junc_pix_wall
                ru = camera.fx * (pt_c[0] / pt_c[2]) + camera.cx - uv_j_id[0]
                rv = camera.fy * (pt_c[1] / pt_c[2]) + camera.cy - uv_j_id[1]
                hw_j = _huber_sqrt_weights(np.array([ru, rv], dtype=np.float64), delta=10.0)
                r_out[row] = wp * hw_j[0] * ru
                r_out[row + 1] = wp * hw_j[1] * rv
                if build_jac and J_out is not None:
                    xi, yi, zi = pt_c
                    du = np.array([camera.fx / zi, 0.0, -camera.fx * xi / (zi * zi)], dtype=np.float64) @ camera.R
                    dv = np.array([0.0, camera.fy / zi, -camera.fy * yi / (zi * zi)], dtype=np.float64) @ camera.R
                    c_l, c_r = 6 * s_l, 6 * s_r
                    J_out[row, c_l : c_l + 3] = 0.5 * wp * hw_j[0] * du
                    J_out[row, c_l + 3 : c_l + 6] = 0.5 * wp * hw_j[0] * dt_l * du
                    J_out[row, c_r : c_r + 3] = 0.5 * wp * hw_j[0] * du
                    J_out[row, c_r + 3 : c_r + 6] = 0.5 * wp * hw_j[0] * dt_r * du
                    J_out[row + 1, c_l : c_l + 3] = 0.5 * wp * hw_j[1] * dv
                    J_out[row + 1, c_l + 3 : c_l + 6] = 0.5 * wp * hw_j[1] * dt_l * dv
                    J_out[row + 1, c_r : c_r + 3] = 0.5 * wp * hw_j[1] * dv
                    J_out[row + 1, c_r + 3 : c_r + 6] = 0.5 * wp * hw_j[1] * dt_r * dv
                row += 2

        return r_out, J_out

    # Run coupled LM iterations (with 1 outer refinement of gap-bounce timestamps if present)
    has_gap_junc = any(jc["kind"] in ("GROUND_BOUNCE_GAP", "WALL_BOUNCE_GAP") for jc in junctions)
    outer_rounds = 2 if has_gap_junc else 1
    for outer in range(outer_rounds):
        lam = 1e-2
        for _ in range(30):
            r_all, J_all = _eval_residuals_and_jacobian(x, build_jac=True)
            if r_all is None or J_all is None:
                return None
            if not (np.all(np.isfinite(r_all)) and np.all(np.isfinite(J_all))):
                return None
            if float(np.max(np.abs(J_all))) > 1e6 or float(np.max(np.abs(r_all))) > 1e6:
                return None
            cost_old = float(np.dot(r_all, r_all))
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                JTJ = J_all.T @ J_all
                rhs = J_all.T @ r_all
            if not (np.all(np.isfinite(JTJ)) and np.all(np.isfinite(rhs))):
                return None
            diag = np.maximum(np.diag(JTJ), 1e-6)
            try:
                step = -np.linalg.solve(JTJ + lam * np.diag(diag), rhs)
            except np.linalg.LinAlgError:
                return None
            if not np.all(np.isfinite(step)):
                return None
            step_norm = float(np.linalg.norm(step))
            if step_norm > 5.0:
                step = step * (5.0 / step_norm)
            x_new = x + step
            r_new, _ = _eval_residuals_and_jacobian(x_new, build_jac=False)
            if r_new is None:
                lam *= 10.0
                continue
            cost_new = float(np.dot(r_new, r_new))
            if cost_new <= cost_old:
                x = x_new
                lam = max(1e-6, lam * 0.5)
                if float(np.linalg.norm(step)) < 1e-6:
                    break
            else:
                lam *= 5.0

        # Update gap junction timestamps via 1D golden-section search if any gap junctions exist
        if outer == 0 and has_gap_junc:
            for j_idx, jc in enumerate(junctions):
                if jc["kind"] not in ("GROUND_BOUNCE_GAP", "WALL_BOUNCE_GAP"):
                    continue
                t_lo = float(seg_ts[j_idx][-1]) + 1e-4
                t_hi = float(seg_ts[j_idx + 1][0]) - 1e-4
                if t_hi <= t_lo + 1e-3:
                    continue
                p_l = x[6 * j_idx : 6 * j_idx + 3]
                v_l = x[6 * j_idx + 3 : 6 * j_idx + 6]
                p_r = x[6 * (j_idx + 1) : 6 * (j_idx + 1) + 3]
                v_r = x[6 * (j_idx + 1) + 3 : 6 * (j_idx + 1) + 6]
                best_t = junc_t[j_idx]
                best_err = float("inf")
                for cand_t in np.linspace(t_lo, t_hi, 17):
                    dl = cand_t - seg_tref[j_idx]
                    dr = cand_t - seg_tref[j_idx + 1]
                    pl_t = p_l + v_l * dl + 0.5 * g_vec * (dl ** 2)
                    pr_t = p_r + v_r * dr + 0.5 * g_vec * (dr ** 2)
                    err = float(np.sum((pl_t - pr_t) ** 2))
                    if jc["kind"] == "GROUND_BOUNCE_GAP":
                        err += (pl_t[1] - float(ground_y)) ** 2 + (pr_t[1] - float(ground_y)) ** 2
                    if err < best_err:
                        best_err = err
                        best_t = float(cand_t)
                junc_t[j_idx] = best_t

    # Extract per-segment solutions & verify physical validity + reprojection accuracy
    seg_results: List[Dict[str, Any]] = []
    for s_idx in range(m):
        p_s = x[6 * s_idx : 6 * s_idx + 3].copy()
        v_s = x[6 * s_idx + 3 : 6 * s_idx + 6].copy()
        tr_s = float(seg_tref[s_idx])
        if float(np.linalg.norm(v_s)) > 45.0:
            return None
        tau_s = seg_ts[s_idx] - tr_s
        pts3 = p_s + np.outer(tau_s, v_s) + 0.5 * np.outer(tau_s ** 2, g_vec)
        pts_c = (camera.R @ pts3.T).T + camera.t
        if np.any(pts_c[:, 2] <= 0.05) or np.any(pts_c[:, 2] > 200.0):
            return None
        proj = camera.project_points(pts3)
        errs = np.linalg.norm(proj - seg_uv[s_idx], axis=1)
        rmse_px = float(np.sqrt(np.mean(errs ** 2)))
        if not math.isfinite(rmse_px) or rmse_px > float(max_reproj_rmse_px):
            return None

        # Landing time/point for this segment
        land_t: Optional[float] = None
        land_pt: Optional[np.ndarray] = None
        if s_idx < m - 1 and junctions[s_idx]["kind"] in ("GROUND_BOUNCE_CUSP", "GROUND_BOUNCE_GAP"):
            land_t = float(junc_t[s_idx])
            dt_l = land_t - tr_s
            land_pt = p_s + v_s * dt_l + 0.5 * g_vec * (dt_l ** 2)
        else:
            # Solve y(t) = ground_y after seg_ts[0]
            dt0 = float(seg_ts[s_idx][0]) - tr_s
            p_start = p_s + v_s * dt0 + 0.5 * g_vec * (dt0 ** 2)
            v_start = v_s + g_vec * dt0
            disc = float(v_start[1] ** 2 + 2.0 * float(gravity) * (p_start[1] - float(ground_y)))
            if disc > 0.0:
                dt_land = float((v_start[1] + math.sqrt(disc)) / float(gravity))
                if 0.0 < dt_land <= 15.0:
                    land_t = float(seg_ts[s_idx][0]) + dt_land
                    land_pt = p_start + v_start * dt_land + 0.5 * g_vec * (dt_land ** 2)

        def _make_fns(p_cap: np.ndarray, v_cap: np.ndarray, tr_cap: float):
            def _pos_at(t_q: float) -> np.ndarray:
                dt_q = float(t_q) - tr_cap
                return p_cap + v_cap * dt_q + 0.5 * g_vec * (dt_q ** 2)

            def _vel_at(t_q: float) -> np.ndarray:
                dt_q = float(t_q) - tr_cap
                return v_cap + g_vec * dt_q

            return _pos_at, _vel_at

        pos_fn, vel_fn = _make_fns(p_s, v_s, tr_s)
        seg_results.append({
            "success": True,
            "status": "OK_COUPLED",
            "t_ref": tr_s,
            "p0_world": p_s,
            "v0_world": v_s,
            "reproj_rmse_px": rmse_px,
            "landing_time": land_t,
            "landing_point": land_pt,
            "position_at": pos_fn,
            "velocity_at": vel_fn,
        })

    # Compute coupled junction 3D points
    junc_results: List[Dict[str, Any]] = []
    for j_idx, jc in enumerate(junctions):
        t_j = float(junc_t[j_idx])
        pl = seg_results[j_idx]["position_at"](t_j)
        pr = seg_results[j_idx + 1]["position_at"](t_j)
        gap_m = float(np.linalg.norm(pl - pr))
        pmid = 0.5 * (pl + pr)
        junc_results.append({
            **jc,
            "t_j": t_j,
            "position_m": [float(pmid[0]), float(pmid[1]), float(pmid[2])],
            "gap_m": gap_m,
        })

    return {
        "success": True,
        "segments": seg_results,
        "junctions": junc_results,
    }


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, payload: Any) -> None:
    """Atomically write JSON with allow_nan=False so readers never observe partial files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _ensure_project_imports(repo_root: Path) -> None:
    ee318 = str(repo_root / "EE318_Tennis_Trajectory")
    if ee318 not in sys.path:
        sys.path.insert(0, ee318)


def resolve_tracknet_gray_config(
    repo_root: Path,
    model_path: Optional[str] = None,
    threads: Optional[int] = None,
) -> Dict[str, Any]:
    """Resolve verified TrackNet grayscale model path and preprocessing metadata from train_config.json."""
    env_path = os.environ.get("EE318_TRACKNET_MODEL_PATH", "").strip()
    resolved = model_path or env_path or str(repo_root / DEFAULT_GRAY_MODEL_REL)
    resolved_path = Path(resolved)

    train_cfg: Dict[str, Any] = {}
    cfg_path = resolved_path.parent / "train_config.json"
    if cfg_path.is_file():
        try:
            train_cfg = read_json(cfg_path)
        except Exception:
            train_cfg = {}

    if threads is None:
        env_threads = os.environ.get("EE318_TRACKNET_THREADS", "8").strip()
        try:
            intra_threads = max(1, int(env_threads))
        except ValueError:
            intra_threads = 8
    else:
        intra_threads = max(1, int(threads))

    env_device = os.environ.get("EE318_TRACKNET_DEVICE", "auto").strip().lower() or "auto"

    grayscale = bool(train_cfg.get("grayscale", True))
    conf_threshold = int(train_cfg.get("conf_threshold", 100))

    return {
        "model_path": str(resolved_path),
        "model_exists": resolved_path.is_file(),
        "train_config_path": str(cfg_path) if cfg_path.is_file() else None,
        "grayscale": grayscale,
        "conf_threshold": conf_threshold,
        "input_order": ["t (current)", "t-33.3ms (prev)", "t-66.7ms (preprev)"],
        "input_resolution": [640, 360],
        "normalization": "float32 / 255.0, channels concatenated as [curr_BGR, prev_BGR, preprev_BGR] -> NCHW (1, 9, 360, 640)",
        "coordinate_restore": "cx * 2 * (orig_w / 1280.0), cy * 2 * (orig_h / 720.0)",
        "stride_mode": "dynamic_33ms",
        "device": env_device,
        "intra_op_num_threads": intra_threads,
        "inter_op_num_threads": 1,
        "roi_mode": "adaptive_256_on_mono_lock",
        "prefetch_workers": 2,
    }


def validate_calibration_snapshot(calibration: Dict[str, Any]) -> Tuple[int, int]:
    """Validate calibration snapshot dict and return (width, height); raise ValueError if invalid."""
    if not isinstance(calibration, dict):
        raise ValueError("标定快照无效：内容不是 JSON 对象")
    intr = calibration.get("intrinsics")
    ext = calibration.get("extrinsic_current")
    if not isinstance(intr, dict) or not isinstance(ext, dict):
        raise ValueError("标定快照无效：缺少 intrinsics 或 extrinsic_current")
    if not ext.get("valid"):
        raise ValueError("标定快照无效：extrinsic_current.valid 不为 true，无法进行三维重建")

    try:
        k_mat = np.asarray(intr["camera_matrix"], dtype=np.float64)
        dist = np.asarray(intr["dist_coeffs"], dtype=np.float64).reshape(-1)
        rvec = np.asarray(ext["rvec"], dtype=np.float64).reshape(3)
        tvec = np.asarray(ext["tvec"], dtype=np.float64).reshape(3)
    except Exception as exc:
        raise ValueError(f"标定快照无效：缺少必要矩阵或向量 ({exc})") from exc

    if k_mat.shape != (3, 3) or not np.all(np.isfinite(k_mat)):
        raise ValueError("标定快照无效：camera_matrix 形状或数值非法")
    if k_mat[0, 0] <= 0 or k_mat[1, 1] <= 0:
        raise ValueError("标定快照无效：焦距必须为正数")
    if not np.all(np.isfinite(dist)) or not np.all(np.isfinite(rvec)) or not np.all(np.isfinite(tvec)):
        raise ValueError("标定快照无效：dist_coeffs/rvec/tvec 存在 NaN 或 Inf")

    res = intr.get("resolution") or calibration.get("resolution") or [1280, 720]
    if isinstance(res, (list, tuple)) and len(res) == 2:
        width, height = int(res[0]), int(res[1])
    else:
        width, height = 1280, 720
    return width, height


def camera_from_calib_snapshot(repo_root: Path, calibration: Dict[str, Any]):
    """Construct project CameraModel from a validated calibration snapshot dict."""
    _ensure_project_imports(repo_root)
    from src.camera_geometry import CameraModel

    width, height = validate_calibration_snapshot(calibration)
    intr = calibration["intrinsics"]
    ext = calibration["extrinsic_current"]
    return CameraModel(
        intr["camera_matrix"],
        intr["dist_coeffs"],
        ext["rvec"],
        ext["tvec"],
        resolution=(width, height),
    )


def _dist_2d(p1: Sequence[float], p2: Sequence[float]) -> float:
    return float(math.hypot(float(p1[0]) - float(p2[0]), float(p1[1]) - float(p2[1])))


def _is_point_in_bounds(pt: Tuple[float, float], width: int, height: int) -> bool:
    u, v = pt
    return math.isfinite(u) and math.isfinite(v) and 0.0 <= u < float(width) and 0.0 <= v < float(height)


def _predict_local_continuity(
    target_t: float,
    neighbors: List[Tuple[float, Tuple[float, float]]],
    exclude_t: float,
    max_window_s: float = 0.08,
) -> Optional[Tuple[float, float]]:
    """Estimate expected 2D pixel position at target_t from nearby agreed/consistent anchors."""
    cands = [item for item in neighbors if abs(item[0] - exclude_t) > 1e-6 and abs(item[0] - target_t) <= max_window_s]
    if not cands:
        return None
    before = [item for item in cands if item[0] < target_t]
    after = [item for item in cands if item[0] > target_t]
    if before and after:
        t0, p0 = max(before, key=lambda x: x[0])
        t1, p1 = min(after, key=lambda x: x[0])
        dt = t1 - t0
        if dt > 1e-6:
            alpha = (target_t - t0) / dt
            return (p0[0] + alpha * (p1[0] - p0[0]), p0[1] + alpha * (p1[1] - p0[1]))
    side = before if len(before) >= len(after) else after
    if len(side) >= 2:
        side = sorted(side, key=lambda x: abs(x[0] - target_t))[:2]
        side.sort(key=lambda x: x[0])
        (t0, p0), (t1, p1) = side
        dt = t1 - t0
        if dt > 1e-6:
            alpha = (target_t - t0) / dt
            return (p0[0] + alpha * (p1[0] - p0[0]), p0[1] + alpha * (p1[1] - p0[1]))
    # Single nearest neighbor
    _, pn = min(cands, key=lambda x: abs(x[0] - target_t))
    return (float(pn[0]), float(pn[1]))


def _compute_mono_clusters(rows: List[Dict[str, Any]], max_dt_s: float = 0.10) -> set[int]:
    """Return frame numbers belonging to a continuous LOCKED Mono cluster of size >= 3."""
    valid = [
        (int(r["frame"]), float(r["capture_s"]), (float(r["mono_uv"][0]), float(r["mono_uv"][1])))
        for r in rows
        if r.get("mono_state") == "LOCKED" and r.get("mono_uv") is not None
    ]
    confirmed: set[int] = set()
    cluster: List[Tuple[int, float, Tuple[float, float]]] = []

    def flush():
        if len(cluster) >= 3:
            for item in cluster:
                confirmed.add(item[0])

    for item in valid:
        if not cluster:
            cluster = [item]
            continue
        prev = cluster[-1]
        dt = item[1] - prev[1]
        dist = _dist_2d(item[2], prev[2])
        if 0.0 < dt <= max_dt_s and dist <= max(120.0, 3500.0 * dt):
            cluster.append(item)
        else:
            flush()
            cluster = [item]
    flush()
    return confirmed


def run_tracknet_review(
    clip_dir: Path,
    repo_root: Path,
    model_path: Optional[str] = None,
    threads: Optional[int] = None,
    detector_factory: Optional[Callable[[Dict[str, Any]], Any]] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """Run offline TrackNet 2D review against sealed unmarked frames and compare with live Mono."""
    _ensure_project_imports(repo_root)
    from scripts.infer_offline import find_dynamic_stride_indices
    from src.tracknet_detector import TrackNetDetector

    mono_path = clip_dir / "mono_realtime.json"
    manifest_path = clip_dir / "manifest.json"
    frames_dir = clip_dir / "frames"
    if not mono_path.is_file() or not manifest_path.is_file():
        raise RuntimeError(f"录制片段未完成封存（缺少 mono_realtime.json 或 manifest.json）: {clip_dir}")

    mono_doc = read_json(mono_path)
    recorded_rows = list(mono_doc.get("frames") or [])
    if not recorded_rows:
        raise RuntimeError("录制片段没有可复核的帧记录")
    width, height = mono_doc.get("frame_size", [1280, 720])
    width, height = int(width), int(height)

    cfg = resolve_tracknet_gray_config(repo_root, model_path=model_path, threads=threads)
    conf_threshold = int(cfg["conf_threshold"])

    # Distinguish real TrackNet ONNX/PT from test doubles explicitly.
    if detector_factory is not None:
        detector = detector_factory(cfg)
        is_real_tracknet = False
        engine_type = getattr(detector, "engine_type", "test_double")
        algorithm_label = getattr(detector, "algorithm_label", "测试替身 (非真实 TrackNet)")
    else:
        detector = TrackNetDetector(
            model_path=cfg["model_path"],
            device=cfg["device"],
            force_grayscale=cfg["grayscale"],
            strict=True,
            intra_op_num_threads=cfg["intra_op_num_threads"],
            inter_op_num_threads=cfg["inter_op_num_threads"],
        )
        cfg["active_providers"] = list(getattr(detector, "active_providers", []) or [])
        is_real_tracknet = True
        engine_type = "tracknet_gray_onnx" if detector.use_onnx else "tracknet_gray_pt"
        algorithm_label = (
            "TrackNetV2 Gray ONNX (public_gray_base)"
            if detector.use_onnx
            else "TrackNetV2 Gray PyTorch"
        )

    total = len(recorded_rows)
    history_buffer: deque[Tuple[int, float, np.ndarray]] = deque(maxlen=64)
    raw_results: List[Dict[str, Any]] = []
    last_cb_time = 0.0
    use_grayscale = bool(cfg.get("grayscale", True))
    roi_frames_count = 0
    full_frames_count = 0
    last_mono_anchor: Optional[Tuple[float, Tuple[float, float]]] = None

    def _decode_and_prepare(path_str: str) -> Optional[np.ndarray]:
        if is_real_tracknet and use_grayscale:
            gray = cv2.imread(path_str, cv2.IMREAD_GRAYSCALE)
            if gray is None or gray.size == 0:
                return None
            if gray.shape[:2] != (360, 640):
                gray = cv2.resize(gray, (640, 360))
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        img_bgr = cv2.imread(path_str, cv2.IMREAD_COLOR)
        if img_bgr is None or img_bgr.size == 0:
            return None
        if is_real_tracknet and img_bgr.shape[:2] != (360, 640):
            img_bgr = cv2.resize(img_bgr, (640, 360))
        return img_bgr

    prefetch_depth = 8
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="tn-prefetch") as prefetch_pool:
        pending_futs: Dict[int, Any] = {}

        def _schedule(i: int) -> None:
            if 0 <= i < total and i not in pending_futs:
                fn = int(recorded_rows[i]["frame"])
                fp = frames_dir / f"{fn}.jpg"
                if fp.is_file():
                    pending_futs[i] = prefetch_pool.submit(_decode_and_prepare, str(fp))

        for pre_i in range(min(prefetch_depth, total)):
            _schedule(pre_i)

        for idx, row in enumerate(recorded_rows):
            _schedule(idx + prefetch_depth)
            frame_num = int(row["frame"])
            capture_s = float(row["capture_s"])
            img_path = frames_dir / f"{frame_num}.jpg"
            mono_state = str(row.get("state") or "UNKNOWN")
            mono_is_estimate = bool(row.get("mono_is_estimate", mono_state == "COAST"))
            mono_uv = row.get("observed_uv")
            mono_est_uv = row.get("estimate_uv")

            # Track latest verified Mono lock as optional 256x256 ROI center
            roi_center: Optional[Tuple[float, float]] = None
            if mono_state == "LOCKED" and mono_uv is not None and len(mono_uv) == 2:
                cand_pt = (float(mono_uv[0]), float(mono_uv[1]))
                if _is_point_in_bounds(cand_pt, width, height):
                    roi_center = cand_pt
                    last_mono_anchor = (capture_s, cand_pt)
            elif last_mono_anchor is not None and 0.0 <= (capture_s - last_mono_anchor[0]) <= 0.10:
                roi_center = last_mono_anchor[1]

            fut = pending_futs.pop(idx, None)
            if fut is None and not img_path.is_file():
                raw_results.append({
                    "frame": frame_num,
                    "capture_s": capture_s,
                    "mono_state": mono_state,
                    "mono_is_estimate": mono_is_estimate,
                    "mono_uv": mono_uv,
                    "mono_estimate_uv": mono_est_uv,
                    "tracknet_status": "MISSING_IMAGE",
                    "tracknet_uv": None,
                    "tracknet_raw_uv": None,
                    "tracknet_conf": 0,
                    "triplet_frames": None,
                })
            else:
                img = fut.result() if fut is not None else _decode_and_prepare(str(img_path))
                if img is None or img.size == 0:
                    raw_results.append({
                        "frame": frame_num,
                        "capture_s": capture_s,
                        "mono_state": mono_state,
                        "mono_is_estimate": mono_is_estimate,
                        "mono_uv": mono_uv,
                        "mono_estimate_uv": mono_est_uv,
                        "tracknet_status": "INVALID_IMAGE",
                        "tracknet_uv": None,
                        "tracknet_raw_uv": None,
                        "tracknet_conf": 0,
                        "triplet_frames": None,
                    })
                else:
                    history_buffer.append((frame_num, capture_s, img))
                    hist_tuples = [(h[0], h[1]) for h in history_buffer]
                    pair = find_dynamic_stride_indices(hist_tuples, target_dt_33=1.0 / 30.0)
                    if pair is None:
                        raw_results.append({
                            "frame": frame_num,
                            "capture_s": capture_s,
                            "mono_state": mono_state,
                            "mono_is_estimate": mono_is_estimate,
                            "mono_uv": mono_uv,
                            "mono_estimate_uv": mono_est_uv,
                            "tracknet_status": "WARMUP",
                            "tracknet_uv": None,
                            "tracknet_raw_uv": None,
                            "tracknet_conf": 0,
                            "triplet_frames": None,
                        })
                    else:
                        pos_preprev, pos_prev = pair
                        f_preprev, _, img_preprev = history_buffer[pos_preprev]
                        f_prev, _, img_prev = history_buffer[pos_prev]
                        if is_real_tracknet:
                            if roi_center is not None:
                                roi_frames_count += 1
                            else:
                                full_frames_count += 1
                            x_pred, y_pred, conf_raw = detector.process_3_frames(
                                img_preprev,
                                img_prev,
                                img,
                                roi_center=roi_center,
                                orig_size=(width, height),
                                pre_prepared=True,
                            )
                        else:
                            full_frames_count += 1
                            x_pred, y_pred, conf_raw = detector.process_3_frames(
                                img_preprev, img_prev, img, orig_size=(width, height)
                            )
                        conf_val = int(conf_raw) if conf_raw is not None else 0
                        triplet = [int(f_preprev), int(f_prev), frame_num]
                        if x_pred is not None and y_pred is not None and conf_val >= conf_threshold:
                            pt = (float(x_pred), float(y_pred))
                            if _is_point_in_bounds(pt, width, height):
                                tn_status = "DETECTED"
                                tn_uv = [pt[0], pt[1]]
                            else:
                                tn_status = "OUTLIER"
                                tn_uv = None
                            tn_raw = [pt[0], pt[1]]
                        elif conf_val > 0 and conf_val < conf_threshold:
                            tn_status = "LOW_CONFIDENCE"
                            tn_uv = None
                            tn_raw = [float(x_pred), float(y_pred)] if (x_pred is not None and y_pred is not None) else None
                        else:
                            tn_status = "MISSED"
                            tn_uv = None
                            tn_raw = None

                        raw_results.append({
                            "frame": frame_num,
                            "capture_s": capture_s,
                            "mono_state": mono_state,
                            "mono_is_estimate": mono_is_estimate,
                            "mono_uv": mono_uv,
                            "mono_estimate_uv": mono_est_uv,
                            "tracknet_status": tn_status,
                            "tracknet_uv": tn_uv,
                            "tracknet_raw_uv": tn_raw,
                            "tracknet_conf": conf_val,
                            "triplet_frames": triplet,
                            "roi_mode": "roi_256" if (is_real_tracknet and roi_center is not None) else "full_640",
                            "roi_center": [round(roi_center[0], 1), round(roi_center[1], 1)] if (is_real_tracknet and roi_center is not None) else None,
                        })

            now = time.monotonic()
            if progress_cb and (idx == 0 or idx == total - 1 or (now - last_cb_time) >= 0.2):
                last_cb_time = now
                progress_cb(idx + 1, total, f"F{frame_num}")

    cfg["roi_frames"] = roi_frames_count
    cfg["full_frames"] = full_frames_count

    # Post-pass: reject isolated TrackNet spatial outlier spikes
    det_indices = [i for i, r in enumerate(raw_results) if r["tracknet_status"] == "DETECTED" and r["tracknet_uv"] is not None]
    for k, i in enumerate(det_indices):
        curr = raw_results[i]
        has_prev = k > 0
        has_next = k + 1 < len(det_indices)
        jump_prev = False
        jump_next = False
        if has_prev:
            prev_r = raw_results[det_indices[k - 1]]
            dt_p = max(1e-3, curr["capture_s"] - prev_r["capture_s"])
            jump_prev = _dist_2d(curr["tracknet_uv"], prev_r["tracknet_uv"]) > max(180.0, 4500.0 * dt_p)
        if has_next:
            next_r = raw_results[det_indices[k + 1]]
            dt_n = max(1e-3, next_r["capture_s"] - curr["capture_s"])
            jump_next = _dist_2d(curr["tracknet_uv"], next_r["tracknet_uv"]) > max(180.0, 4500.0 * dt_n)
        if (has_prev and has_next and jump_prev and jump_next):
            curr["tracknet_status"] = "OUTLIER"
            curr["tracknet_uv"] = None

    # Build anchor pool for conflict resolution (agreed points + continuous Mono clusters)
    mono_clusters = _compute_mono_clusters(raw_results)
    anchor_pool: List[Tuple[float, Tuple[float, float]]] = []
    for r in raw_results:
        m_valid = r["mono_state"] == "LOCKED" and r["mono_uv"] is not None
        t_valid = r["tracknet_status"] == "DETECTED" and r["tracknet_uv"] is not None
        if m_valid and t_valid and _dist_2d(r["mono_uv"], r["tracknet_uv"]) <= 15.0:
            mid = (0.5 * (r["mono_uv"][0] + r["tracknet_uv"][0]), 0.5 * (r["mono_uv"][1] + r["tracknet_uv"][1]))
            anchor_pool.append((r["capture_s"], mid))
        elif m_valid and r["frame"] in mono_clusters:
            anchor_pool.append((r["capture_s"], (float(r["mono_uv"][0]), float(r["mono_uv"][1]))))

    # Build missing frame list across [min_frame..max_frame] without shifting any index
    frame_nums = [r["frame"] for r in raw_results]
    recorded_set = set(frame_nums)
    missing_frames = [f for f in range(frame_nums[0], frame_nums[-1] + 1) if f not in recorded_set]
    raw_by_frame = {r["frame"]: r for r in raw_results}

    # Pre-collect valid detection points for TRACKNET_ONLY neighbor confirmation
    all_support_pts: List[Tuple[int, float, Tuple[float, float]]] = []
    for r in raw_results:
        if r["mono_state"] == "LOCKED" and r["mono_uv"] is not None:
            all_support_pts.append((r["frame"], r["capture_s"], (float(r["mono_uv"][0]), float(r["mono_uv"][1]))))
        if r["tracknet_status"] == "DETECTED" and r["tracknet_uv"] is not None:
            all_support_pts.append((r["frame"], r["capture_s"], (float(r["tracknet_uv"][0]), float(r["tracknet_uv"][1]))))

    counts = {
        "AGREE": 0,
        "LARGE_DEVIATION": 0,
        "MONO_ONLY": 0,
        "TRACKNET_ONLY": 0,
        "BOTH_NONE": 0,
        "MISSING_FRAME": len(missing_frames),
        "accepted_observations": 0,
        "tracknet_detected": 0,
        "tracknet_warmup": 0,
        "tracknet_low_conf": 0,
        "tracknet_missed": 0,
        "tracknet_outlier": 0,
    }
    deviation_list: List[float] = []
    compared_frames: List[Dict[str, Any]] = []

    for fnum in range(frame_nums[0], frame_nums[-1] + 1):
        if fnum not in raw_by_frame:
            compared_frames.append({
                "frame": fnum,
                "capture_s": None,
                "mono_state": "MISSING_FRAME",
                "mono_is_estimate": False,
                "mono_uv": None,
                "tracknet_status": "MISSING_FRAME",
                "tracknet_uv": None,
                "tracknet_raw_uv": None,
                "tracknet_conf": 0,
                "triplet_frames": None,
                "comparison": "MISSING_FRAME",
                "distance_px": None,
                "accepted_uv": None,
                "accepted_source": "NONE",
                "decision_rule": "MISSING_FRAME",
                "decision_reason": f"原始帧 F{fnum} 录制缺失，不进行补帧或串帧",
            })
            continue

        r = raw_by_frame[fnum]
        tn_status = r["tracknet_status"]
        if tn_status == "DETECTED":
            counts["tracknet_detected"] += 1
        elif tn_status == "WARMUP":
            counts["tracknet_warmup"] += 1
        elif tn_status == "LOW_CONFIDENCE":
            counts["tracknet_low_conf"] += 1
        elif tn_status == "OUTLIER":
            counts["tracknet_outlier"] += 1
        elif tn_status == "MISSED":
            counts["tracknet_missed"] += 1

        m_valid = r["mono_state"] == "LOCKED" and r["mono_uv"] is not None
        t_valid = tn_status == "DETECTED" and r["tracknet_uv"] is not None
        dist_px: Optional[float] = None
        accepted_uv: Optional[List[float]] = None
        accepted_source = "NONE"
        decision_rule = ""
        decision_reason = ""

        if m_valid and t_valid:
            dist_px = round(_dist_2d(r["mono_uv"], r["tracknet_uv"]), 3)
            deviation_list.append(dist_px)
            if dist_px <= 15.0:
                comparison = "AGREE"
                accepted_uv = [
                    0.5 * (float(r["mono_uv"][0]) + float(r["tracknet_uv"][0])),
                    0.5 * (float(r["mono_uv"][1]) + float(r["tracknet_uv"][1])),
                ]
                accepted_source = "FUSED_AGREE"
                decision_rule = "AGREE_MIDPOINT"
                decision_reason = f"Mono 与 TrackNet 偏差 {dist_px:.2f} px (≤ 15 px)，取双源均值"
            else:
                comparison = "LARGE_DEVIATION"
                # Check if TrackNet detected the previous frame's ball (prev-frame echo in 3-frame stack)
                trip = r.get("triplet_frames")
                prev_echo_px: Optional[float] = None
                if isinstance(trip, list) and len(trip) == 3:
                    prev_rec = raw_by_frame.get(int(trip[1]))
                    if prev_rec is not None and prev_rec.get("mono_uv") is not None:
                        prev_echo_px = _dist_2d(r["tracknet_uv"], prev_rec["mono_uv"])
                if prev_echo_px is not None and prev_echo_px <= 12.0 and fnum in mono_clusters:
                    accepted_uv = [float(r["mono_uv"][0]), float(r["mono_uv"][1])]
                    accepted_source = "MONO_CONFIRMED_TN_PREV_ECHO"
                    decision_rule = "TRACKNET_PREV_FRAME_ECHO"
                    decision_reason = (
                        f"偏差 {dist_px:.2f} px；TrackNet 命中前一帧 F{int(trip[1])} 残影"
                        f"（距前帧 Mono 仅 {prev_echo_px:.1f} px），采纳当前帧连续簇 Mono"
                    )
                else:
                    expected = _predict_local_continuity(r["capture_s"], anchor_pool, r["capture_s"])
                    if expected is not None:
                        res_m = _dist_2d(r["mono_uv"], expected)
                        res_t = _dist_2d(r["tracknet_uv"], expected)
                        mono_wins = (res_m <= 35.0 and res_t > 60.0) or (
                            res_m <= 25.0 and res_t >= max(30.0, 2.5 * max(res_m, 4.0))
                        )
                        tn_wins = (res_t <= 35.0 and res_m > 60.0) or (
                            res_t <= 25.0 and res_m >= max(30.0, 2.5 * max(res_t, 4.0))
                        )
                        if mono_wins and not tn_wins:
                            accepted_uv = [float(r["mono_uv"][0]), float(r["mono_uv"][1])]
                            accepted_source = "MONO_CONTINUITY"
                            decision_rule = "MONO_CONTINUITY"
                            decision_reason = (
                                f"偏差 {dist_px:.2f} px；局部连续性预测残差 Mono={res_m:.1f} px 明显优于 "
                                f"TrackNet={res_t:.1f} px，采纳 Mono"
                            )
                        elif tn_wins and not mono_wins:
                            accepted_uv = [float(r["tracknet_uv"][0]), float(r["tracknet_uv"][1])]
                            accepted_source = "TRACKNET_CONTINUITY"
                            decision_rule = "TRACKNET_CONTINUITY"
                            decision_reason = (
                                f"偏差 {dist_px:.2f} px；局部连续性预测残差 TrackNet={res_t:.1f} px 明显优于 "
                                f"Mono={res_m:.1f} px，采纳 TrackNet"
                            )
                        else:
                            accepted_uv = None
                            accepted_source = "REJECTED_CONFLICT"
                            decision_rule = "CONFLICT_NO_CLEAR_SUPPORT"
                            decision_reason = (
                                f"偏差 {dist_px:.2f} px；双方与局部连续性残差分别为 Mono={res_m:.1f} px、"
                                f"TrackNet={res_t:.1f} px，无明确唯一支持，拒绝该帧"
                            )
                    else:
                        accepted_uv = None
                        accepted_source = "REJECTED_CONFLICT"
                        decision_rule = "CONFLICT_NO_ANCHOR"
                        decision_reason = f"偏差 {dist_px:.2f} px 且缺乏相邻一致锚点，不默认 TrackNet 为真值，拒绝该帧"
        elif m_valid and not t_valid:
            comparison = "MONO_ONLY"
            if fnum in mono_clusters:
                accepted_uv = [float(r["mono_uv"][0]), float(r["mono_uv"][1])]
                accepted_source = "MONO_CONFIRMED"
                decision_rule = "MONO_CLUSTER_CONFIRMED"
                decision_reason = f"仅 Mono 检出（TrackNet 状态: {tn_status}）；位于 ≥3 帧连续锁定簇内，采纳 Mono"
            else:
                accepted_uv = None
                accepted_source = "REJECTED_ISOLATED_MONO"
                decision_rule = "MONO_ISOLATED_REJECT"
                decision_reason = f"仅 Mono 检出（TrackNet 状态: {tn_status}），但缺乏 ≥3 帧连续支持，拒绝孤立点"
        elif t_valid and not m_valid:
            comparison = "TRACKNET_ONLY"
            tn_conf = int(r["tracknet_conf"])
            neighbors = 0
            for sf, st, spt in all_support_pts:
                if sf == fnum:
                    continue
                dt = abs(st - r["capture_s"])
                if dt <= 0.08 and _dist_2d(spt, r["tracknet_uv"]) <= max(120.0, 3500.0 * dt):
                    neighbors += 1
            if tn_conf >= 120 and neighbors >= 2:
                accepted_uv = [float(r["tracknet_uv"][0]), float(r["tracknet_uv"][1])]
                accepted_source = "TRACKNET_CONFIRMED"
                decision_rule = "TRACKNET_CONFIRMED_BY_NEIGHBORS"
                decision_reason = (
                    f"仅 TrackNet 检出（Mono 状态: {r['mono_state']}）；conf={tn_conf} ≥ 120 且有 {neighbors} 个邻近支持，采纳"
                )
            else:
                accepted_uv = None
                accepted_source = "REJECTED_UNCONFIRMED_TRACKNET"
                decision_rule = "TRACKNET_UNCONFIRMED_REJECT"
                decision_reason = (
                    f"仅 TrackNet 检出（Mono 状态: {r['mono_state']}）；conf={tn_conf}、邻近支持={neighbors}，不满足采纳门槛"
                )
        else:
            comparison = "BOTH_NONE"
            accepted_uv = None
            accepted_source = "NONE"
            decision_rule = "NO_VALID_DETECTION"
            mono_note = "COAST 滑行估计（不作为视觉检出）" if r["mono_is_estimate"] else r["mono_state"]
            decision_reason = f"双方均无有效检出（Mono: {mono_note}；TrackNet: {tn_status}）"

        counts[comparison] += 1
        if accepted_uv is not None:
            counts["accepted_observations"] += 1

        compared_frames.append({
            **r,
            "comparison": comparison,
            "distance_px": dist_px,
            "accepted_uv": accepted_uv,
            "accepted_source": accepted_source,
            "decision_rule": decision_rule,
            "decision_reason": decision_reason,
        })

    summary = {
        **counts,
        "total_recorded_frames": total,
        "frame_range": [frame_nums[0], frame_nums[-1]],
        "median_deviation_px": round(float(np.median(deviation_list)), 3) if deviation_list else None,
        "max_deviation_px": round(float(np.max(deviation_list)), 3) if deviation_list else None,
    }

    result = {
        "schema_version": 1,
        "clip_id": mono_doc.get("clip_id", clip_dir.name),
        "created_at": utc_now_iso(),
        "is_real_tracknet": is_real_tracknet,
        "engine_type": engine_type,
        "algorithm_label": algorithm_label,
        "model_config": cfg,
        "rules": {
            "agree_threshold_px": 15.0,
            "continuity_accept_px": 35.0,
            "continuity_reject_px": 60.0,
            "mono_only_min_cluster": 3,
            "tracknet_only_min_conf": 120,
            "tracknet_only_min_neighbors": 2,
            "never_treat_tracknet_as_ground_truth": True,
        },
        "missing_frames": missing_frames,
        "summary": summary,
        "frames": compared_frames,
    }
    write_json_atomic(clip_dir / "tracknet_review.json", result)
    return result


def recompute_review_decisions(review_doc: Dict[str, Any]) -> Dict[str, Any]:
    """Re-evaluate 2D comparison & acceptance decisions on an existing tracknet_review.json
    without re-running TrackNet inference (preserves all raw Mono and TrackNet outputs)."""
    frames_in = list(review_doc.get("frames") or [])
    raw_results = [dict(r) for r in frames_in if r.get("comparison") != "MISSING_FRAME" and r.get("capture_s") is not None]
    if not raw_results:
        return review_doc

    mono_clusters = _compute_mono_clusters(raw_results)
    anchor_pool: List[Tuple[float, Tuple[float, float]]] = []
    all_support_pts: List[Tuple[int, float, Tuple[float, float]]] = []
    for r in raw_results:
        m_valid = r.get("mono_state") == "LOCKED" and r.get("mono_uv") is not None
        t_valid = r.get("tracknet_status") == "DETECTED" and r.get("tracknet_uv") is not None
        if m_valid:
            all_support_pts.append((int(r["frame"]), float(r["capture_s"]), (float(r["mono_uv"][0]), float(r["mono_uv"][1]))))
        if t_valid:
            all_support_pts.append((int(r["frame"]), float(r["capture_s"]), (float(r["tracknet_uv"][0]), float(r["tracknet_uv"][1]))))
        if m_valid and t_valid and _dist_2d(r["mono_uv"], r["tracknet_uv"]) <= 15.0:
            mid = (0.5 * (r["mono_uv"][0] + r["tracknet_uv"][0]), 0.5 * (r["mono_uv"][1] + r["tracknet_uv"][1]))
            anchor_pool.append((float(r["capture_s"]), mid))
        elif m_valid and int(r["frame"]) in mono_clusters:
            anchor_pool.append((float(r["capture_s"]), (float(r["mono_uv"][0]), float(r["mono_uv"][1]))))

    raw_by_frame = {int(r["frame"]): r for r in raw_results}
    frame_nums = sorted(raw_by_frame)
    missing_frames = [f for f in range(frame_nums[0], frame_nums[-1] + 1) if f not in raw_by_frame]

    counts = {
        "AGREE": 0,
        "LARGE_DEVIATION": 0,
        "MONO_ONLY": 0,
        "TRACKNET_ONLY": 0,
        "BOTH_NONE": 0,
        "MISSING_FRAME": len(missing_frames),
        "accepted_observations": 0,
        "tracknet_detected": 0,
        "tracknet_warmup": 0,
        "tracknet_low_conf": 0,
        "tracknet_missed": 0,
        "tracknet_outlier": 0,
    }
    deviation_list: List[float] = []
    compared_frames: List[Dict[str, Any]] = []

    for fnum in range(frame_nums[0], frame_nums[-1] + 1):
        if fnum not in raw_by_frame:
            compared_frames.append({
                "frame": fnum,
                "capture_s": None,
                "mono_state": "MISSING_FRAME",
                "mono_is_estimate": False,
                "mono_uv": None,
                "tracknet_status": "MISSING_FRAME",
                "tracknet_uv": None,
                "tracknet_raw_uv": None,
                "tracknet_conf": 0,
                "triplet_frames": None,
                "comparison": "MISSING_FRAME",
                "distance_px": None,
                "accepted_uv": None,
                "accepted_source": "NONE",
                "decision_rule": "MISSING_FRAME",
                "decision_reason": f"原始帧 F{fnum} 录制缺失，不进行补帧或串帧",
            })
            continue

        r = raw_by_frame[fnum]
        tn_status = r["tracknet_status"]
        if tn_status == "DETECTED":
            counts["tracknet_detected"] += 1
        elif tn_status == "WARMUP":
            counts["tracknet_warmup"] += 1
        elif tn_status == "LOW_CONFIDENCE":
            counts["tracknet_low_conf"] += 1
        elif tn_status == "OUTLIER":
            counts["tracknet_outlier"] += 1
        elif tn_status == "MISSED":
            counts["tracknet_missed"] += 1

        m_valid = r["mono_state"] == "LOCKED" and r["mono_uv"] is not None
        t_valid = tn_status == "DETECTED" and r["tracknet_uv"] is not None
        dist_px: Optional[float] = None
        accepted_uv: Optional[List[float]] = None
        accepted_source = "NONE"
        decision_rule = ""
        decision_reason = ""

        if m_valid and t_valid:
            dist_px = round(_dist_2d(r["mono_uv"], r["tracknet_uv"]), 3)
            deviation_list.append(dist_px)
            if dist_px <= 15.0:
                comparison = "AGREE"
                accepted_uv = [
                    0.5 * (float(r["mono_uv"][0]) + float(r["tracknet_uv"][0])),
                    0.5 * (float(r["mono_uv"][1]) + float(r["tracknet_uv"][1])),
                ]
                accepted_source = "FUSED_AGREE"
                decision_rule = "AGREE_MIDPOINT"
                decision_reason = f"Mono 与 TrackNet 偏差 {dist_px:.2f} px (≤ 15 px)，取双源均值"
            else:
                comparison = "LARGE_DEVIATION"
                trip = r.get("triplet_frames")
                prev_echo_px: Optional[float] = None
                if isinstance(trip, list) and len(trip) == 3:
                    prev_rec = raw_by_frame.get(int(trip[1]))
                    if prev_rec is not None and prev_rec.get("mono_uv") is not None:
                        prev_echo_px = _dist_2d(r["tracknet_uv"], prev_rec["mono_uv"])
                if prev_echo_px is not None and prev_echo_px <= 12.0 and fnum in mono_clusters:
                    accepted_uv = [float(r["mono_uv"][0]), float(r["mono_uv"][1])]
                    accepted_source = "MONO_CONFIRMED_TN_PREV_ECHO"
                    decision_rule = "TRACKNET_PREV_FRAME_ECHO"
                    decision_reason = (
                        f"偏差 {dist_px:.2f} px；TrackNet 命中前一帧 F{int(trip[1])} 残影"
                        f"（距前帧 Mono 仅 {prev_echo_px:.1f} px），采纳当前帧连续簇 Mono"
                    )
                else:
                    expected = _predict_local_continuity(r["capture_s"], anchor_pool, r["capture_s"])
                    if expected is not None:
                        res_m = _dist_2d(r["mono_uv"], expected)
                        res_t = _dist_2d(r["tracknet_uv"], expected)
                        mono_wins = (res_m <= 35.0 and res_t > 60.0) or (
                            res_m <= 25.0 and res_t >= max(30.0, 2.5 * max(res_m, 4.0))
                        )
                        tn_wins = (res_t <= 35.0 and res_m > 60.0) or (
                            res_t <= 25.0 and res_m >= max(30.0, 2.5 * max(res_t, 4.0))
                        )
                        if mono_wins and not tn_wins:
                            accepted_uv = [float(r["mono_uv"][0]), float(r["mono_uv"][1])]
                            accepted_source = "MONO_CONTINUITY"
                            decision_rule = "MONO_CONTINUITY"
                            decision_reason = (
                                f"偏差 {dist_px:.2f} px；局部连续性预测残差 Mono={res_m:.1f} px 明显优于 "
                                f"TrackNet={res_t:.1f} px，采纳 Mono"
                            )
                        elif tn_wins and not mono_wins:
                            accepted_uv = [float(r["tracknet_uv"][0]), float(r["tracknet_uv"][1])]
                            accepted_source = "TRACKNET_CONTINUITY"
                            decision_rule = "TRACKNET_CONTINUITY"
                            decision_reason = (
                                f"偏差 {dist_px:.2f} px；局部连续性预测残差 TrackNet={res_t:.1f} px 明显优于 "
                                f"Mono={res_m:.1f} px，采纳 TrackNet"
                            )
                        else:
                            accepted_uv = None
                            accepted_source = "REJECTED_CONFLICT"
                            decision_rule = "CONFLICT_NO_CLEAR_SUPPORT"
                            decision_reason = (
                                f"偏差 {dist_px:.2f} px；双方与局部连续性残差分别为 Mono={res_m:.1f} px、"
                                f"TrackNet={res_t:.1f} px，无明确唯一支持，拒绝该帧"
                            )
                    else:
                        accepted_uv = None
                        accepted_source = "REJECTED_CONFLICT"
                        decision_rule = "CONFLICT_NO_ANCHOR"
                        decision_reason = f"偏差 {dist_px:.2f} px 且缺乏相邻一致锚点，不默认 TrackNet 为真值，拒绝该帧"
        elif m_valid and not t_valid:
            comparison = "MONO_ONLY"
            if fnum in mono_clusters:
                accepted_uv = [float(r["mono_uv"][0]), float(r["mono_uv"][1])]
                accepted_source = "MONO_CONFIRMED"
                decision_rule = "MONO_CLUSTER_CONFIRMED"
                decision_reason = f"仅 Mono 检出（TrackNet 状态: {tn_status}）；位于 ≥3 帧连续锁定簇内，采纳 Mono"
            else:
                accepted_uv = None
                accepted_source = "REJECTED_ISOLATED_MONO"
                decision_rule = "MONO_ISOLATED_REJECT"
                decision_reason = f"仅 Mono 检出（TrackNet 状态: {tn_status}），但缺乏 ≥3 帧连续支持，拒绝孤立点"
        elif t_valid and not m_valid:
            comparison = "TRACKNET_ONLY"
            tn_conf = int(r["tracknet_conf"])
            neighbors = 0
            for sf, st, spt in all_support_pts:
                if sf == fnum:
                    continue
                dt = abs(st - r["capture_s"])
                if dt <= 0.08 and _dist_2d(spt, r["tracknet_uv"]) <= max(120.0, 3500.0 * dt):
                    neighbors += 1
            if tn_conf >= 120 and neighbors >= 2:
                accepted_uv = [float(r["tracknet_uv"][0]), float(r["tracknet_uv"][1])]
                accepted_source = "TRACKNET_CONFIRMED"
                decision_rule = "TRACKNET_CONFIRMED_BY_NEIGHBORS"
                decision_reason = (
                    f"仅 TrackNet 检出（Mono 状态: {r['mono_state']}）；conf={tn_conf} ≥ 120 且有 {neighbors} 个邻近支持，采纳"
                )
            else:
                accepted_uv = None
                accepted_source = "REJECTED_UNCONFIRMED_TRACKNET"
                decision_rule = "TRACKNET_UNCONFIRMED_REJECT"
                decision_reason = (
                    f"仅 TrackNet 检出（Mono 状态: {r['mono_state']}）；conf={tn_conf}、邻近支持={neighbors}，不满足采纳门槛"
                )
        else:
            comparison = "BOTH_NONE"
            accepted_uv = None
            accepted_source = "NONE"
            decision_rule = "NO_VALID_DETECTION"
            mono_note = "COAST 滑行估计（不作为视觉检出）" if r.get("mono_is_estimate") else r.get("mono_state")
            decision_reason = f"双方均无有效检出（Mono: {mono_note}；TrackNet: {tn_status}）"

        counts[comparison] += 1
        if accepted_uv is not None:
            counts["accepted_observations"] += 1

        compared_frames.append({
            **r,
            "comparison": comparison,
            "distance_px": dist_px,
            "accepted_uv": accepted_uv,
            "accepted_source": accepted_source,
            "decision_rule": decision_rule,
            "decision_reason": decision_reason,
        })

    updated = dict(review_doc)
    updated["summary"] = {
        **counts,
        "total_recorded_frames": len(raw_results),
        "frame_range": [frame_nums[0], frame_nums[-1]],
        "median_deviation_px": round(float(np.median(deviation_list)), 3) if deviation_list else None,
        "max_deviation_px": round(float(np.max(deviation_list)), 3) if deviation_list else None,
    }
    updated["missing_frames"] = missing_frames
    updated["frames"] = compared_frames
    return updated


def segment_accepted_observations(
    obs_list: List[Tuple[int, float, float, float]],
    max_time_gap_s: float = 0.12,
    cusp_slope_px_per_s: float = 150.0,
    wall_cusp_slope_px_per_s: float = 200.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split accepted (frame, capture_s, u, v) observations across time gaps, jumps,
    ground-bounce cusps in v(t) (including gentle secondary & boundary bounces), and
    wall-bounce reversals in u(t).

    Returns (segments, excluded_bounce_frames).
    """
    if not obs_list:
        return [], []

    ordered = sorted(obs_list, key=lambda x: x[0])
    # Step A: split on time gaps or large 2D jumps
    raw_chunks: List[Tuple[str, List[Tuple[int, float, float, float]]]] = []
    cur: List[Tuple[int, float, float, float]] = [ordered[0]]
    cur_reason = "START"

    for item in ordered[1:]:
        prev = cur[-1]
        dt = item[1] - prev[1]
        dist = math.hypot(item[2] - prev[2], item[3] - prev[3])
        if dt > max_time_gap_s:
            raw_chunks.append((cur_reason, cur))
            cur = [item]
            cur_reason = "TIME_GAP"
        elif dist > max(120.0, 3500.0 * max(1e-3, dt)):
            raw_chunks.append((cur_reason, cur))
            cur = [item]
            cur_reason = "SPATIAL_JUMP"
        else:
            cur.append(item)
    raw_chunks.append((cur_reason, cur))

    # Step B: split across ground-bounce cusps in v(t) and wall-bounce reversals in u(t)
    segments: List[Dict[str, Any]] = []
    bounce_frames: List[Dict[str, Any]] = []
    seg_id = 0

    for start_reason, chunk in raw_chunks:
        n = len(chunk)
        # Collect (index, reason, extremum_metric)
        events: List[Tuple[int, str, float]] = []
        if n >= 5:
            for k in range(1, n - 1):
                w_pre = min(3, k)
                w_post = min(3, n - 1 - k)
                dt_before = chunk[k][1] - chunk[k - w_pre][1]
                dt_after = chunk[k + w_post][1] - chunk[k][1]
                if dt_before <= 1e-6 or dt_after <= 1e-6:
                    continue

                # 1) Ground bounce: local maximum of v (falling then rising in image y)
                vk = chunk[k][3]
                loc_lo = max(0, k - 2)
                loc_hi = min(n, k + 3)
                local_vs = [chunk[j][3] for j in range(loc_lo, loc_hi)]
                if vk >= max(local_vs) - 1e-6:
                    v_slope_before = (vk - chunk[k - w_pre][3]) / dt_before
                    v_slope_after = (chunk[k + w_post][3] - vk) / dt_after
                    dv_before = vk - chunk[k - w_pre][3]
                    dv_after = vk - chunk[k + w_post][3]
                    is_ground_cusp = False
                    if w_pre >= 2 and w_post >= 2:
                        # Standard bounce OR gentle secondary bounce (local prominence >= 4 px)
                        if v_slope_before > cusp_slope_px_per_s and v_slope_after < -cusp_slope_px_per_s:
                            is_ground_cusp = True
                        elif (
                            v_slope_before > 45.0
                            and v_slope_after < -45.0
                            and (v_slope_before - v_slope_after) > 130.0
                            and dv_before >= 4.0
                            and dv_after >= 4.0
                        ):
                            is_ground_cusp = True
                    else:
                        # Sharp boundary bounce right before/after a gap (e.g., k = n-2)
                        dv_1_pre = vk - chunk[k - 1][3]
                        dv_1_post = vk - chunk[k + 1][3]
                        if (
                            v_slope_before > 300.0
                            and v_slope_after < -500.0
                            and dv_1_post >= 20.0
                        ) or (
                            v_slope_before > 500.0
                            and v_slope_after < -300.0
                            and dv_1_pre >= 20.0
                        ):
                            is_ground_cusp = True

                    if is_ground_cusp:
                        if not events or events[-1][1] != "GROUND_BOUNCE_CUSP" or k - events[-1][0] > 4:
                            events.append((k, "GROUND_BOUNCE_CUSP", vk))
                        elif vk > events[-1][2]:
                            events[-1] = (k, "GROUND_BOUNCE_CUSP", vk)
                        continue

                # 2) Wall bounce: sharp horizontal reversal in u(t) (local max or min)
                if w_pre >= 2 and w_post >= 2:
                    uk = chunk[k][2]
                    local_us = [chunk[j][2] for j in range(loc_lo, loc_hi)]
                    u_slope_before = (uk - chunk[k - w_pre][2]) / dt_before
                    u_slope_after = (chunk[k + w_post][2] - uk) / dt_after
                    is_right_wall = (
                        uk >= max(local_us) - 1e-6
                        and u_slope_before > wall_cusp_slope_px_per_s
                        and u_slope_after < -wall_cusp_slope_px_per_s
                    )
                    is_left_wall = (
                        uk <= min(local_us) + 1e-6
                        and u_slope_before < -wall_cusp_slope_px_per_s
                        and u_slope_after > wall_cusp_slope_px_per_s
                    )
                    # Also handle slightly noisy 1-3 frame wall impact (wider 4-frame window)
                    if not (is_right_wall or is_left_wall) and k >= 4 and k <= n - 5:
                        dt_b4 = chunk[k][1] - chunk[k - 4][1]
                        dt_a4 = chunk[k + 4][1] - chunk[k][1]
                        if dt_b4 > 1e-6 and dt_a4 > 1e-6:
                            us_b4 = (uk - chunk[k - 4][2]) / dt_b4
                            us_a4 = (chunk[k + 4][2] - uk) / dt_a4
                            wider_us = [chunk[j][2] for j in range(k - 3, k + 4)]
                            is_right_wall = (
                                uk >= max(wider_us) - 1e-6
                                and us_b4 > 180.0
                                and us_a4 < -180.0
                            )
                            is_left_wall = (
                                uk <= min(wider_us) + 1e-6
                                and us_b4 < -180.0
                                and us_a4 > 180.0
                            )
                    if is_right_wall or is_left_wall:
                        metric = uk if is_right_wall else -uk
                        if not events or k - events[-1][0] > 4:
                            events.append((k, "WALL_BOUNCE_CUSP", metric))
                        elif events[-1][1] == "WALL_BOUNCE_CUSP" and metric > events[-1][2]:
                            events[-1] = (k, "WALL_BOUNCE_CUSP", metric)

        if not events:
            seg_id += 1
            segments.append({
                "segment_id": f"seg_{seg_id}",
                "split_in_reason": start_reason,
                "bounce_frame_info": None,
                "wall_frame_info": None,
                "observations": chunk,
            })
            continue

        slice_start = 0
        reason = start_reason
        prev_bounce_info = None
        prev_wall_info = None
        for k, ev_reason, _ in events:
            pre = chunk[slice_start:k]
            if pre:
                seg_id += 1
                segments.append({
                    "segment_id": f"seg_{seg_id}",
                    "split_in_reason": reason,
                    "bounce_frame_info": prev_bounce_info if reason == "GROUND_BOUNCE_CUSP" else None,
                    "wall_frame_info": prev_wall_info if reason == "WALL_BOUNCE_CUSP" else None,
                    "observations": pre,
                })
            if ev_reason == "GROUND_BOUNCE_CUSP":
                binfo = {
                    "frame": chunk[k][0],
                    "capture_s": chunk[k][1],
                    "uv": [float(chunk[k][2]), float(chunk[k][3])],
                    "reason": "GROUND_BOUNCE_CUSP",
                }
                bounce_frames.append(binfo)
                prev_bounce_info = binfo
                prev_wall_info = None
            elif ev_reason == "WALL_BOUNCE_CUSP":
                prev_wall_info = {
                    "frame": chunk[k][0],
                    "capture_s": chunk[k][1],
                    "uv": [float(chunk[k][2]), float(chunk[k][3])],
                    "reason": "WALL_BOUNCE_CUSP",
                }
                prev_bounce_info = None
            else:
                prev_bounce_info = None
                prev_wall_info = None
            slice_start = k + 1
            reason = ev_reason

        tail = chunk[slice_start:]
        if tail:
            seg_id += 1
            segments.append({
                "segment_id": f"seg_{seg_id}",
                "split_in_reason": reason,
                "bounce_frame_info": prev_bounce_info if reason == "GROUND_BOUNCE_CUSP" else None,
                "wall_frame_info": prev_wall_info if reason == "WALL_BOUNCE_CUSP" else None,
                "observations": tail,
            })

    # Post-pass: if a boundary ground bounce left a tiny 1-2 frame post-bounce stub immediately
    # before a brief TIME_GAP (<= 0.16s) continuing the same upward arc, merge the stub into
    # the following segment while preserving the bounce anchor!
    merged_segments: List[Dict[str, Any]] = []
    idx = 0
    while idx < len(segments):
        cur_seg = segments[idx]
        if (
            idx + 1 < len(segments)
            and cur_seg["split_in_reason"] == "GROUND_BOUNCE_CUSP"
            and len(cur_seg["observations"]) <= 2
            and segments[idx + 1]["split_in_reason"] == "TIME_GAP"
        ):
            nxt_seg = segments[idx + 1]
            o_last = cur_seg["observations"][-1]
            o_next = nxt_seg["observations"][0]
            dt_gap = o_next[1] - o_last[1]
            dist_gap = math.hypot(o_next[2] - o_last[2], o_next[3] - o_last[3])
            if 0.0 < dt_gap <= 0.16 and dist_gap <= max(180.0, 3500.0 * dt_gap):
                merged = dict(nxt_seg)
                merged["segment_id"] = cur_seg["segment_id"]
                merged["split_in_reason"] = cur_seg["split_in_reason"]
                merged["bounce_frame_info"] = cur_seg["bounce_frame_info"]
                merged["wall_frame_info"] = cur_seg.get("wall_frame_info")
                merged["observations"] = list(cur_seg["observations"]) + list(nxt_seg["observations"])
                merged_segments.append(merged)
                idx += 2
                continue
        merged_segments.append(cur_seg)
        idx += 1

    # Re-index segment IDs sequentially
    for new_i, seg in enumerate(merged_segments, 1):
        seg["segment_id"] = f"seg_{new_i}"

    return merged_segments, bounce_frames


def _trim_post_impact_segments(
    segments_raw: List[Dict[str, Any]],
    camera,
    gravity: float = 9.81,
    ground_y: float = BALL_RADIUS_M,
) -> List[Dict[str, Any]]:
    """Detect bounce-anchored ballistic segments whose tail continues past physical ground impact
    (e.g., tracker briefly following a floor shadow or post-landing roll without a clear v(t) cusp).

    When trimming to t <= land_time + 0.015s cuts reprojection RMSE by >= 2x (to <= 4.0 px),
    trims the airborne arc cleanly at impact so it never dives below ground or poisons coupled BA.
    """
    from src.camera_geometry import ray_ground_intersection

    out: List[Dict[str, Any]] = []
    for idx, seg in enumerate(segments_raw):
        obs = seg["observations"]
        binfo = seg.get("bounce_frame_info")
        if (
            seg.get("split_in_reason") == "GROUND_BOUNCE_CUSP"
            and binfo is not None
            and binfo.get("uv") is not None
            and len(obs) >= 12
        ):
            ray_b = camera.pixel_to_ray(float(binfo["uv"][0]), float(binfo["uv"][1]))
            p_b = ray_ground_intersection(ray_b.origin_world, ray_b.direction_world, ground_y=ground_y)
            if p_b is not None and np.all(np.isfinite(p_b)):
                ts_all = [o[1] for o in obs]
                uv_all = [(o[2], o[3]) for o in obs]
                full_fit = fit_bounce_anchored_ballistic(
                    ts_all, uv_all, camera, float(binfo["capture_s"]), p_b,
                    gravity=gravity, ground_y=ground_y, max_reproj_rmse_px=60.0,
                )
                # Check if full fit is poor OR ends noticeably past predicted impact time
                full_rmse = full_fit["reproj_rmse_px"] if full_fit is not None else 999.0
                full_land_t = full_fit["landing_time"] if full_fit is not None else None
                needs_trim = (
                    (full_fit is None)
                    or (full_land_t is None and full_rmse > 4.5)
                    or (full_land_t is not None and ts_all[-1] > full_land_t + 0.045 and full_rmse > 4.5)
                )
                if needs_trim:
                    # Fit reliable early prefix (~60% of observations, at least 8) to estimate true impact time
                    seed_n = max(8, min(len(obs) - 4, int(round(len(obs) * 0.65))))
                    seed_fit = fit_bounce_anchored_ballistic(
                        ts_all[:seed_n], uv_all[:seed_n], camera, float(binfo["capture_s"]), p_b,
                        gravity=gravity, ground_y=ground_y, max_reproj_rmse_px=10.0,
                    )
                    if seed_fit is not None and seed_fit["landing_time"] is not None:
                        t_imp = float(seed_fit["landing_time"])
                        cut = sum(1 for t_v in ts_all if t_v <= t_imp + 0.020)
                        if 8 <= cut <= len(obs) - 3:
                            trim_fit = fit_bounce_anchored_ballistic(
                                ts_all[:cut], uv_all[:cut], camera, float(binfo["capture_s"]), p_b,
                                gravity=gravity, ground_y=ground_y, max_reproj_rmse_px=6.0,
                            )
                            if (
                                trim_fit is not None
                                and trim_fit["reproj_rmse_px"] <= 4.0
                                and (full_fit is None or trim_fit["reproj_rmse_px"] <= 0.45 * full_rmse)
                            ):
                                trimmed = dict(seg)
                                trimmed["observations"] = list(obs[:cut])
                                trimmed["trimmed_impact_time_s"] = trim_fit["landing_time"]
                                out.append(trimmed)
                                # If tail is a substantial rolling segment (>= 8 obs & >= 0.18s), keep as separate tail
                                tail_obs = list(obs[cut:])
                                if len(tail_obs) >= 8 and (tail_obs[-1][1] - tail_obs[0][1]) >= 0.18:
                                    out.append({
                                        "segment_id": f"{seg['segment_id']}_tail",
                                        "split_in_reason": "POST_IMPACT_TAIL",
                                        "bounce_frame_info": None,
                                        "wall_frame_info": None,
                                        "observations": tail_obs,
                                    })
                                continue
        out.append(seg)

    for new_i, seg in enumerate(out, 1):
        seg["segment_id"] = f"seg_{new_i}"
    return out


def _classify_gap_junction(
    seg_left: Dict[str, Any],
    seg_right: Dict[str, Any],
    max_gap_s: float = 0.25,
) -> Optional[Dict[str, Any]]:
    """Detect whether a short TIME_GAP / SPATIAL_JUMP between two adjacent segments is an
    in-gap ground bounce or wall bounce belonging to the same continuous throw."""
    obs_l = seg_left["observations"]
    obs_r = seg_right["observations"]
    if len(obs_l) < 3 or len(obs_r) < 3:
        return None
    dt_gap = obs_r[0][1] - obs_l[-1][1]
    eff_max_gap = 0.32 if seg_left.get("trimmed_impact_time_s") is not None else max_gap_s
    if dt_gap <= 0.0 or dt_gap > eff_max_gap:
        return None
    # Check reasonable 2D proximity across the brief gap
    dist_gap = math.hypot(obs_r[0][2] - obs_l[-1][2], obs_r[0][3] - obs_l[-1][3])
    if dist_gap > max(220.0, 3200.0 * dt_gap):
        return None

    # End velocity of seg_left & start velocity of seg_right
    wl = min(3, len(obs_l) - 1)
    wr = min(3, len(obs_r) - 1)
    dt_l = max(1e-4, obs_l[-1][1] - obs_l[-1 - wl][1])
    dt_r = max(1e-4, obs_r[wr][1] - obs_r[0][1])
    vu_l = (obs_l[-1][2] - obs_l[-1 - wl][2]) / dt_l
    vv_l = (obs_l[-1][3] - obs_l[-1 - wl][3]) / dt_l
    vu_r = (obs_r[wr][2] - obs_r[0][2]) / dt_r
    vv_r = (obs_r[wr][3] - obs_r[0][3]) / dt_r

    # 1) Wall bounce during gap: strong horizontal reversal
    if (vu_l > 150.0 and vu_r < -150.0) or (vu_l < -150.0 and vu_r > 150.0):
        return {
            "kind": "WALL_BOUNCE_GAP",
            "t_j": 0.5 * (obs_l[-1][1] + obs_r[0][1]),
            "frame": None,
            "uv": None,
        }

    # 2) Ground bounce during gap: falling before gap (vv_l > 120) and either rising after gap
    #    OR bounced noticeably upward across the gap (obs_r[0].v < obs_l[-1].v - 35)
    if vv_l > 120.0 and (vv_r < -80.0 or obs_r[0][3] < obs_l[-1][3] - 35.0):
        t_init = seg_left.get("trimmed_impact_time_s")
        if t_init is None or not (obs_l[-1][1] - 0.03 <= float(t_init) <= obs_r[0][1] - 1e-3):
            t_init = 0.5 * (obs_l[-1][1] + obs_r[0][1])
        return {
            "kind": "GROUND_BOUNCE_GAP",
            "t_j": float(t_init),
            "frame": None,
            "uv": None,
        }
    return None


def run_offline_3d_reconstruction(
    clip_dir: Path,
    repo_root: Path,
    review_doc: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Reconstruct hindsight gravity-constrained 3D ball positions from accepted 2D observations.

    Supports continuous multi-bounce, wall-rebound, and ground-roll tracking:
    - Splits across time gaps, spatial jumps, ground-bounce cusps, and wall-bounce reversals.
    - Jointly optimizes connected multi-segment throws with coupled Levenberg-Marquardt BA so
      pre-bounce, post-bounce, and wall-rebound segments meet continuously (< 1-2 cm) without
      short-arc depth drift.
    - Reconstructs floor-rolling tails on the calibrated plane Y = BALL_RADIUS_M when ballistic
      curvature is absent and floor-plane friction kinematics match pixels tightly.
    """
    _ensure_project_imports(repo_root)
    from src.camera_geometry import ray_ground_intersection
    from src.trajectory_fitter import GravityTrajectoryFitter

    mono_doc = read_json(clip_dir / "mono_realtime.json")
    calib_path = clip_dir / "calibration_snapshot.json"
    if not calib_path.is_file():
        raise ValueError("标定快照文件 calibration_snapshot.json 不存在，无法进行三维重算")
    calib_doc = read_json(calib_path)
    calib_payload = calib_doc.get("camera_calib", calib_doc)
    camera = camera_from_calib_snapshot(repo_root, calib_payload)

    if review_doc is None:
        review_doc = read_json(clip_dir / "tracknet_review.json")

    review_frames = list(review_doc.get("frames") or [])
    review_by_frame = {int(rf["frame"]): rf for rf in review_frames}
    accepted_obs: List[Tuple[int, float, float, float]] = []
    for r in review_frames:
        if r.get("comparison") == "MISSING_FRAME" or r.get("capture_s") is None:
            continue
        uv = r.get("accepted_uv")
        if uv is not None and len(uv) == 2:
            accepted_obs.append((int(r["frame"]), float(r["capture_s"]), float(uv[0]), float(uv[1])))

    segments_raw, bounce_frames = segment_accepted_observations(accepted_obs)
    segments_raw = _trim_post_impact_segments(segments_raw, camera, ground_y=BALL_RADIUS_M)
    bounce_by_frame = {int(b["frame"]): b for b in bounce_frames}
    fitter = GravityTrajectoryFitter(ground_y=BALL_RADIUS_M)

    # Pre-identify clear ground-rolling segments so they don't break coupled ballistic chains
    roll_candidates: Dict[int, Dict[str, Any]] = {}
    for idx, seg in enumerate(segments_raw):
        obs = seg["observations"]
        if len(obs) >= 5:
            ts_s = [o[1] for o in obs]
            uv_s = [(o[2], o[3]) for o in obs]
            span_s = ts_s[-1] - ts_s[0]
            if span_s >= 0.25:
                roll_fit = fit_ground_roll_segment(
                    ts_s, uv_s, camera, ground_y=BALL_RADIUS_M,
                    max_reproj_rmse_px=5.0, max_speed_mps=6.0, max_accel_mps2=3.5, min_time_span_s=0.25,
                )
                if roll_fit is not None:
                    roll_candidates[idx] = roll_fit

    # Group consecutive ballistic segments into connected throw chains
    n_segs = len(segments_raw)
    chains: List[Tuple[List[int], List[Dict[str, Any]]]] = []
    cur_indices: List[int] = []
    cur_juncs: List[Dict[str, Any]] = []

    for idx in range(n_segs):
        if idx in roll_candidates:
            if cur_indices:
                chains.append((cur_indices, cur_juncs))
                cur_indices, cur_juncs = [], []
            chains.append(([idx], []))
            continue

        if not cur_indices:
            cur_indices = [idx]
            continue

        seg = segments_raw[idx]
        prev_seg = segments_raw[cur_indices[-1]]
        jc: Optional[Dict[str, Any]] = None
        if seg["split_in_reason"] == "GROUND_BOUNCE_CUSP" and seg.get("bounce_frame_info") is not None:
            bi = seg["bounce_frame_info"]
            jc = {
                "kind": "GROUND_BOUNCE_CUSP",
                "t_j": float(bi["capture_s"]),
                "frame": int(bi["frame"]),
                "uv": bi.get("uv"),
                "binfo": bi,
            }
        elif seg["split_in_reason"] == "WALL_BOUNCE_CUSP" and seg.get("wall_frame_info") is not None:
            wi = seg["wall_frame_info"]
            jc = {
                "kind": "WALL_BOUNCE_CUSP",
                "t_j": float(wi["capture_s"]),
                "frame": int(wi["frame"]),
                "uv": wi.get("uv"),
                "winfo": wi,
            }
        elif seg["split_in_reason"] in ("TIME_GAP", "SPATIAL_JUMP"):
            jc = _classify_gap_junction(prev_seg, seg, max_gap_s=0.25)

        if jc is not None:
            cur_indices.append(idx)
            cur_juncs.append(jc)
        else:
            chains.append((cur_indices, cur_juncs))
            cur_indices = [idx]
            cur_juncs = []

    if cur_indices:
        chains.append((cur_indices, cur_juncs))

    # Solve each chain with coupled BA (falling back cleanly to sub-chains or single-segment fits)
    solved_by_idx: Dict[int, Dict[str, Any]] = {}
    solved_juncs: Dict[Tuple[int, int], Dict[str, Any]] = {}

    def _solve_chain_recursive(idxs: List[int], jcs: List[Dict[str, Any]]) -> None:
        if len(idxs) == 1:
            return
        sub_segs = [segments_raw[i] for i in idxs]
        coupled = fit_coupled_ballistic_chain(sub_segs, jcs, camera, fitter, ground_y=BALL_RADIUS_M)
        if coupled is not None and coupled["success"]:
            for local_i, global_i in enumerate(idxs):
                solved_by_idx[global_i] = {
                    **coupled["segments"][local_i],
                    "coupled": True,
                }
            for local_j, jc_res in enumerate(coupled["junctions"]):
                solved_juncs[(idxs[local_j], idxs[local_j + 1])] = jc_res
            return
        # Fallback 1: if length > 2 and the last segment is short/noisy, try dropping the tail first
        # so an upstream gap bounce stays coupled!
        if len(idxs) > 2:
            sub_prefix = [segments_raw[i] for i in idxs[:-1]]
            coupled_pre = fit_coupled_ballistic_chain(sub_prefix, jcs[:-1], camera, fitter, ground_y=BALL_RADIUS_M)
            if coupled_pre is not None and coupled_pre["success"]:
                for local_i, global_i in enumerate(idxs[:-1]):
                    solved_by_idx[global_i] = {
                        **coupled_pre["segments"][local_i],
                        "coupled": True,
                    }
                for local_j, jc_res in enumerate(coupled_pre["junctions"]):
                    solved_juncs[(idxs[local_j], idxs[local_j + 1])] = jc_res
                return
        # Fallback 2: split at the first gap junction and retry sub-chains
        gap_pos = next((k for k, jc in enumerate(jcs) if jc["kind"].endswith("_GAP")), None)
        if gap_pos is not None:
            _solve_chain_recursive(idxs[: gap_pos + 1], jcs[:gap_pos])
            _solve_chain_recursive(idxs[gap_pos + 1 :], jcs[gap_pos + 1 :])
            return
        # Fallback 3: shrink from the tail
        if len(idxs) > 2:
            _solve_chain_recursive(idxs[:-1], jcs[:-1])

    for c_idxs, c_juncs in chains:
        if len(c_idxs) >= 2:
            _solve_chain_recursive(c_idxs, c_juncs)

    # Map each recorded frame to its reconstructed 3D result (None when insufficient/failed)
    frame_3d_map: Dict[int, Dict[str, Any]] = {}
    segment_summaries: List[Dict[str, Any]] = []
    hindsight_points: List[Dict[str, Any]] = []

    prev_seg_landing: Optional[np.ndarray] = None
    prev_seg_id: Optional[str] = None
    seg_runtime: Dict[int, Dict[str, Any]] = {}

    for idx, seg in enumerate(segments_raw):
        seg_id = seg["segment_id"]
        obs = seg["observations"]
        seg_frames = [o[0] for o in obs]
        seg_times = [o[1] for o in obs]
        seg_uv = [(o[2], o[3]) for o in obs]

        # Handle junction right before this segment
        junc_in = solved_juncs.get((idx - 1, idx)) if idx > 0 else None
        bounce_anchor_pt: Optional[np.ndarray] = None
        bounce_anchor_t: Optional[float] = None
        binfo = seg.get("bounce_frame_info")

        if junc_in is not None:
            bp_list = junc_in["position_m"]
            is_gnd_junc = junc_in["kind"] in ("GROUND_BOUNCE_CUSP", "GROUND_BOUNCE_GAP")
            if is_gnd_junc:
                bounce_anchor_pt = np.asarray(bp_list, dtype=np.float64)
                bounce_anchor_t = float(junc_in["t_j"])
                if binfo is not None:
                    binfo["position_m"] = bp_list
            if junc_in.get("frame") is not None:
                jf = int(junc_in["frame"])
                frame_3d_map[jf] = {
                    "position_m": bp_list,
                    "velocity_mps": None,
                    "status": "BOUNCE_CONTACT" if is_gnd_junc else "WALL_BOUNCE_CONTACT",
                    "reason": (
                        "触地瞬间三维接触点（多段耦合优化）"
                        if is_gnd_junc
                        else "墙面反弹三维接触点（多段耦合优化）"
                    ),
                    "segment_id": prev_seg_id or seg_id,
                    "is_bounce": True,
                    "is_wall_bounce": not is_gnd_junc,
                    "is_hindsight": True,
                }
                hindsight_points.append({
                    "frame": jf,
                    "segment_id": prev_seg_id or seg_id,
                    "position_m": bp_list,
                    "is_bounce": True,
                })
        elif seg["split_in_reason"] == "GROUND_BOUNCE_CUSP" and binfo is not None:
            bf = int(binfo["frame"])
            bt = float(binfo["capture_s"])
            buv = binfo.get("uv")
            ray_pt = None
            if buv is not None:
                ray_b = camera.pixel_to_ray(float(buv[0]), float(buv[1]))
                cand = ray_ground_intersection(ray_b.origin_world, ray_b.direction_world, ground_y=BALL_RADIUS_M)
                if cand is not None:
                    arr = np.asarray(cand, dtype=np.float64).reshape(3)
                    if np.all(np.isfinite(arr)):
                        ray_pt = arr
            if prev_seg_landing is not None and ray_pt is not None and float(np.linalg.norm(prev_seg_landing - ray_pt)) < 0.35:
                bounce_anchor_pt = 0.5 * (prev_seg_landing + ray_pt)
            elif ray_pt is not None:
                bounce_anchor_pt = ray_pt
            elif prev_seg_landing is not None:
                bounce_anchor_pt = prev_seg_landing.copy()

            if bounce_anchor_pt is not None:
                bounce_anchor_t = bt
                bp_list = [float(bounce_anchor_pt[0]), float(bounce_anchor_pt[1]), float(bounce_anchor_pt[2])]
                binfo["position_m"] = bp_list
                frame_3d_map[bf] = {
                    "position_m": bp_list,
                    "velocity_mps": None,
                    "status": "BOUNCE_CONTACT",
                    "reason": "触地瞬间三维接触点（前段落地与触地帧射线交点融合）",
                    "segment_id": prev_seg_id or seg_id,
                    "is_bounce": True,
                    "is_hindsight": True,
                }
                hindsight_points.append({
                    "frame": bf,
                    "segment_id": prev_seg_id or seg_id,
                    "position_m": bp_list,
                    "is_bounce": True,
                })

        fit_ok = False
        pos_fn = None
        vel_fn = None
        reproj_px: Optional[float] = None
        land_xz: Optional[List[float]] = None
        land_time: Optional[float] = None
        land_pt_3d: Optional[np.ndarray] = None
        is_ground_roll = False
        is_coupled = False

        if idx in solved_by_idx:
            sol = solved_by_idx[idx]
            fit_ok = True
            is_coupled = True
            status = "OK"
            reason = "事后重建成功（多段耦合重力优化，触地/墙面连续）"
            pos_fn = sol["position_at"]
            vel_fn = sol["velocity_at"]
            reproj_px = sol["reproj_rmse_px"]
            land_time = sol["landing_time"]
            land_pt_3d = sol["landing_point"]
            if land_pt_3d is not None:
                land_xz = [float(land_pt_3d[0]), float(land_pt_3d[2])]
        elif idx in roll_candidates:
            # Re-fit with optional anchor to preceding bounce/landing point for smooth continuity
            roll_fit = fit_ground_roll_segment(
                seg_times, seg_uv, camera, ground_y=BALL_RADIUS_M,
                start_anchor_pt=bounce_anchor_pt if bounce_anchor_pt is not None else prev_seg_landing,
                start_anchor_t=bounce_anchor_t if bounce_anchor_t is not None else seg_times[0],
                max_reproj_rmse_px=6.5, max_speed_mps=8.0, max_accel_mps2=4.5, min_time_span_s=0.15,
            ) or roll_candidates[idx]
            fit_ok = True
            is_ground_roll = True
            status = "OK_GROUND_ROLL"
            reason = "事后重建成功（地面滚动段，Y=球半径）"
            pos_fn = roll_fit["position_at"]
            vel_fn = roll_fit["velocity_at"]
            reproj_px = roll_fit["reproj_rmse_px"]
            land_pt_3d = roll_fit["landing_point"]
        else:
            # Single-segment fallback: try start-anchored, then end-anchored (if next is ground bounce), then unanchored, then ground-roll
            next_binfo = segments_raw[idx + 1].get("bounce_frame_info") if (idx + 1 < n_segs and segments_raw[idx + 1]["split_in_reason"] == "GROUND_BOUNCE_CUSP") else None
            end_anchor_pt = None
            end_anchor_t = None
            if next_binfo is not None and next_binfo.get("uv") is not None:
                ray_nb = camera.pixel_to_ray(float(next_binfo["uv"][0]), float(next_binfo["uv"][1]))
                cand_nb = ray_ground_intersection(ray_nb.origin_world, ray_nb.direction_world, ground_y=BALL_RADIUS_M)
                if cand_nb is not None and np.all(np.isfinite(cand_nb)):
                    end_anchor_pt = np.asarray(cand_nb, dtype=np.float64).reshape(3)
                    end_anchor_t = float(next_binfo["capture_s"])

            if bounce_anchor_pt is not None and bounce_anchor_t is not None and len(obs) >= 3:
                anchored = fit_bounce_anchored_ballistic(
                    seg_times, seg_uv, camera,
                    t_anchor=bounce_anchor_t, p_anchor=bounce_anchor_pt,
                    v_prior=None, ground_y=BALL_RADIUS_M,
                )
                if anchored is not None and anchored["success"]:
                    fit_ok = True
                    status = "OK"
                    reason = "事后重建成功（触地锚定反弹段，含后续帧）"
                    pos_fn = anchored["position_at"]
                    vel_fn = anchored["velocity_at"]
                    reproj_px = anchored["reproj_rmse_px"]
                    land_time = anchored["landing_time"]
                    land_pt_3d = anchored["landing_point"]
                    if land_pt_3d is not None:
                        land_xz = [float(land_pt_3d[0]), float(land_pt_3d[2])]
                else:
                    status = "FIT_FAILED"
                    reason = "反弹段触地锚定拟合失败"
            elif end_anchor_pt is not None and end_anchor_t is not None and len(obs) >= 3:
                anchored = fit_bounce_anchored_ballistic(
                    seg_times, seg_uv, camera,
                    t_anchor=end_anchor_t, p_anchor=end_anchor_pt,
                    v_prior=None, ground_y=BALL_RADIUS_M, allow_negative_tau=True,
                )
                if anchored is not None and anchored["success"]:
                    fit_ok = True
                    status = "OK"
                    reason = "事后重建成功（落点锚定段，含后续帧）"
                    pos_fn = anchored["position_at"]
                    vel_fn = anchored["velocity_at"]
                    reproj_px = anchored["reproj_rmse_px"]
                    land_time = anchored["landing_time"]
                    land_pt_3d = anchored["landing_point"]
                    if land_pt_3d is not None:
                        land_xz = [float(land_pt_3d[0]), float(land_pt_3d[2])]
                else:
                    status = "FIT_FAILED"
                    reason = "落点锚定拟合失败"
            elif len(obs) < fitter.min_observations:
                status = "INSUFFICIENT_OBSERVATIONS"
                reason = f"该连续弧段仅 {len(obs)} 个已采纳观测点（需至少 {fitter.min_observations} 点）"
            elif seg_times[-1] - seg_times[0] < fitter.min_time_span_s:
                status = "INSUFFICIENT_TIME_SPAN"
                reason = f"该弧段观测跨度 {seg_times[-1] - seg_times[0]:.4f}s 不足 {fitter.min_time_span_s:.4f}s"
            else:
                fit = fitter.fit_from_pixels(seg_times, seg_uv, camera)
                if fit.success:
                    fit_ok = True
                    status = "OK"
                    reason = "事后重建成功（含后续帧）"
                    pos_fn = fit.position_at
                    vel_fn = fit.velocity_at
                    reproj_px = fit.reproj_rmse_px
                    land_time = fit.landing_time
                    land_pt_3d = fit.landing_point
                    if land_pt_3d is not None:
                        land_xz = [float(land_pt_3d[0]), float(land_pt_3d[2])]
                else:
                    status = fit.status
                    reason = fit.failure_reason

            # Final fallback: check if a failed ballistic segment is actually rolling on the floor
            if not fit_ok and len(obs) >= 5:
                roll_fit = fit_ground_roll_segment(
                    seg_times, seg_uv, camera, ground_y=BALL_RADIUS_M,
                    start_anchor_pt=bounce_anchor_pt if bounce_anchor_pt is not None else prev_seg_landing,
                    start_anchor_t=bounce_anchor_t if bounce_anchor_t is not None else seg_times[0],
                )
                if roll_fit is not None:
                    fit_ok = True
                    is_ground_roll = True
                    status = "OK_GROUND_ROLL"
                    reason = "事后重建成功（地面滚动段，Y=球半径）"
                    pos_fn = roll_fit["position_at"]
                    vel_fn = roll_fit["velocity_at"]
                    reproj_px = roll_fit["reproj_rmse_px"]
                    land_pt_3d = roll_fit["landing_point"]

        seg_summary = {
            "segment_id": seg_id,
            "split_in_reason": seg["split_in_reason"],
            "bounce_anchored": bool(bounce_anchor_pt is not None),
            "coupled": is_coupled,
            "is_ground_roll": is_ground_roll,
            "frame_start": seg_frames[0],
            "frame_end": seg_frames[-1],
            "observation_count": len(obs),
            "time_span_s": round(float(seg_times[-1] - seg_times[0]), 6),
            "success": fit_ok,
            "status": status,
            "reason": reason,
            "reproj_rmse_px": round(float(reproj_px), 3) if reproj_px is not None else None,
            "landing_xz_m": land_xz,
            "landing_time_s": float(land_time) if land_time is not None else None,
        }
        segment_summaries.append(seg_summary)

        if fit_ok and pos_fn is not None:
            seg_runtime[idx] = {
                "seg_id": seg_id,
                "frame_start": seg_frames[0],
                "frame_end": seg_frames[-1],
                "pos_fn": pos_fn,
                "vel_fn": vel_fn,
                "summary": seg_summary,
                "reason": reason,
                "is_ground_roll": is_ground_roll,
            }
            for rf in review_frames:
                fnum = int(rf["frame"])
                if not (seg_frames[0] <= fnum <= seg_frames[-1]):
                    continue
                if rf.get("comparison") == "MISSING_FRAME" or rf.get("capture_s") is None:
                    continue
                t_val = float(rf["capture_s"])
                if not is_ground_roll and land_time is not None and t_val > land_time + 0.025:
                    frame_3d_map[fnum] = {
                        "position_m": None,
                        "velocity_mps": None,
                        "status": "PAST_IMPACT",
                        "reason": "该帧位于拟合触地时刻之后，不跨触地外推",
                        "segment_id": seg_id,
                        "is_hindsight": True,
                    }
                    continue
                pos = pos_fn(t_val)
                vel = vel_fn(t_val) if vel_fn is not None else None
                if pos is None or not np.all(np.isfinite(pos)):
                    frame_3d_map[fnum] = {
                        "position_m": None,
                        "velocity_mps": None,
                        "status": "NUMERICAL_INSTABILITY",
                        "reason": "事后三维求值得到非有限值",
                        "segment_id": seg_id,
                        "is_hindsight": True,
                    }
                    continue
                if float(pos[1]) < -0.05:
                    frame_3d_map[fnum] = {
                        "position_m": None,
                        "velocity_mps": None,
                        "status": "BELOW_GROUND",
                        "reason": f"拟合高度 Y={float(pos[1]):.3f} m 低于地面阈值，不补造三维点",
                        "segment_id": seg_id,
                        "is_hindsight": True,
                    }
                    continue
                cam_pt = camera.world_to_camera(np.asarray(pos, dtype=np.float64)).reshape(3)
                if float(cam_pt[2]) <= 0.05:
                    frame_3d_map[fnum] = {
                        "position_m": None,
                        "velocity_mps": None,
                        "status": "INVALID_DEPTH",
                        "reason": f"相机深度 {float(cam_pt[2]):.3f} m 无效",
                        "segment_id": seg_id,
                        "is_hindsight": True,
                    }
                    continue
                pos_list = [float(pos[0]), float(pos[1]), float(pos[2])]
                vel_list = [float(vel[0]), float(vel[1]), float(vel[2])] if vel is not None else None
                frame_3d_map[fnum] = {
                    "position_m": pos_list,
                    "velocity_mps": vel_list,
                    "status": "OK_GROUND_ROLL" if is_ground_roll else "OK",
                    "reason": reason,
                    "segment_id": seg_id,
                    "reproj_rmse_px": seg_summary["reproj_rmse_px"],
                    "landing_xz_m": seg_summary["landing_xz_m"],
                    "landing_time_s": seg_summary["landing_time_s"],
                    "is_ground_roll": is_ground_roll,
                    "is_hindsight": True,
                }
                hindsight_points.append({
                    "frame": fnum,
                    "segment_id": seg_id,
                    "position_m": pos_list,
                })
            prev_seg_landing = land_pt_3d
            prev_seg_id = seg_id
        else:
            prev_seg_landing = None
            prev_seg_id = seg_id
            for fnum in seg_frames:
                frame_3d_map[fnum] = {
                    "position_m": None,
                    "velocity_mps": None,
                    "status": status,
                    "reason": reason,
                    "segment_id": seg_id,
                    "is_hindsight": True,
                }

    # Fill brief transition frames (<= 6 frames) across coupled junctions (wall bounce / in-gap bounce)
    # without ever touching MISSING_FRAME entries.
    for (idx_l, idx_r), jc_res in solved_juncs.items():
        rt_l = seg_runtime.get(idx_l)
        rt_r = seg_runtime.get(idx_r)
        if rt_l is None or rt_r is None:
            continue
        f_lo = rt_l["frame_end"] + 1
        f_hi = rt_r["frame_start"] - 1
        if f_hi < f_lo or (f_hi - f_lo + 1) > 12:
            continue
        t_j = float(jc_res["t_j"])
        is_gnd_junc = jc_res["kind"] in ("GROUND_BOUNCE_CUSP", "GROUND_BOUNCE_GAP")
        gap_candidates = []
        for fnum in range(f_lo, f_hi + 1):
            if fnum in frame_3d_map:
                continue
            rf = review_by_frame.get(fnum)
            if rf is None or rf.get("comparison") == "MISSING_FRAME" or rf.get("capture_s") is None:
                continue
            gap_candidates.append((fnum, float(rf["capture_s"])))
        if not gap_candidates:
            continue
        nearest_f = min(gap_candidates, key=lambda x: abs(x[1] - t_j))[0]
        for fnum, t_val in gap_candidates:
            use_left = t_val <= t_j
            rt = rt_l if use_left else rt_r
            pos = rt["pos_fn"](t_val)
            vel = rt["vel_fn"](t_val)
            if pos is None or not np.all(np.isfinite(pos)):
                continue
            if float(pos[1]) < -0.05:
                pos = np.array([float(pos[0]), BALL_RADIUS_M, float(pos[2])], dtype=np.float64)
            cam_pt = camera.world_to_camera(np.asarray(pos, dtype=np.float64)).reshape(3)
            if float(cam_pt[2]) <= 0.05:
                continue
            is_junc_frame = (fnum == nearest_f) and (jc_res.get("frame") is None)
            pos_list = [float(pos[0]), float(pos[1]), float(pos[2])]
            vel_list = [float(vel[0]), float(vel[1]), float(vel[2])] if vel is not None else None
            frame_3d_map[fnum] = {
                "position_m": pos_list,
                "velocity_mps": vel_list,
                "status": ("BOUNCE_CONTACT" if is_gnd_junc else "WALL_BOUNCE_CONTACT") if is_junc_frame else "OK",
                "reason": "多段耦合过渡帧（触地/墙面反弹平滑衔接）",
                "segment_id": rt["seg_id"],
                "reproj_rmse_px": rt["summary"]["reproj_rmse_px"],
                "landing_xz_m": rt["summary"]["landing_xz_m"],
                "landing_time_s": rt["summary"]["landing_time_s"],
                "is_bounce": is_junc_frame,
                "is_wall_bounce": is_junc_frame and (not is_gnd_junc),
                "is_hindsight": True,
            }
            hindsight_points.append({
                "frame": fnum,
                "segment_id": rt["seg_id"],
                "position_m": pos_list,
                "is_bounce": is_junc_frame,
            })

    # Also bridge 1-4 frame transition between a ballistic bounce/landing and a trailing ground-roll segment
    for idx_r, rt_r in seg_runtime.items():
        if not rt_r.get("is_ground_roll") or idx_r == 0:
            continue
        rt_l = seg_runtime.get(idx_r - 1)
        if rt_l is None:
            continue
        f_lo = rt_l["frame_end"] + 1
        f_hi = rt_r["frame_start"] - 1
        if f_hi < f_lo or (f_hi - f_lo + 1) > 6:
            continue
        for fnum in range(f_lo, f_hi + 1):
            if fnum in frame_3d_map:
                continue
            rf = review_by_frame.get(fnum)
            if rf is None or rf.get("comparison") == "MISSING_FRAME" or rf.get("capture_s") is None:
                continue
            t_val = float(rf["capture_s"])
            pos = rt_r["pos_fn"](t_val)
            vel = rt_r["vel_fn"](t_val)
            if pos is None or not np.all(np.isfinite(pos)):
                continue
            cam_pt = camera.world_to_camera(np.asarray(pos, dtype=np.float64)).reshape(3)
            if float(cam_pt[2]) <= 0.05:
                continue
            pos_list = [float(pos[0]), float(pos[1]), float(pos[2])]
            vel_list = [float(vel[0]), float(vel[1]), float(vel[2])] if vel is not None else None
            frame_3d_map[fnum] = {
                "position_m": pos_list,
                "velocity_mps": vel_list,
                "status": "OK_GROUND_ROLL",
                "reason": "触地转滚动平滑过渡帧",
                "segment_id": rt_r["seg_id"],
                "reproj_rmse_px": rt_r["summary"]["reproj_rmse_px"],
                "is_bounce": fnum == f_lo,
                "is_ground_roll": True,
                "is_hindsight": True,
            }
            hindsight_points.append({
                "frame": fnum,
                "segment_id": rt_r["seg_id"],
                "position_m": pos_list,
                "is_bounce": fnum == f_lo,
            })

    hindsight_points.sort(key=lambda item: int(item["frame"]))

    # Ensure every frame in review_frames has an explicit 3D entry (no silent gaps or fabricated points)
    per_frame_3d: List[Dict[str, Any]] = []
    valid_3d_count = 0
    for rf in review_frames:
        fnum = int(rf["frame"])
        if fnum in frame_3d_map:
            entry = dict(frame_3d_map[fnum])
        elif rf.get("comparison") == "MISSING_FRAME":
            entry = {
                "position_m": None,
                "velocity_mps": None,
                "status": "MISSING_FRAME",
                "reason": f"原始帧 F{fnum} 录制缺失",
                "segment_id": None,
                "is_hindsight": True,
            }
        elif fnum in bounce_by_frame:
            entry = {
                "position_m": None,
                "velocity_mps": None,
                "status": "BOUNCE_CONTACT_FRAME",
                "reason": "触地拐点帧，未能求得有效地面交点",
                "segment_id": None,
                "is_hindsight": True,
            }
        elif rf.get("accepted_uv") is None:
            entry = {
                "position_m": None,
                "velocity_mps": None,
                "status": "NO_ACCEPTED_OBSERVATION",
                "reason": rf.get("decision_reason") or "该帧无已采纳的二维观测",
                "segment_id": None,
                "is_hindsight": True,
            }
        else:
            entry = {
                "position_m": None,
                "velocity_mps": None,
                "status": "NO_VALID_SEGMENT",
                "reason": "未归入任何有效弹道弧段",
                "segment_id": None,
                "is_hindsight": True,
            }
        if entry["position_m"] is not None:
            valid_3d_count += 1
        per_frame_3d.append({"frame": fnum, **entry})

    result = {
        "schema_version": 1,
        "clip_id": mono_doc.get("clip_id", clip_dir.name),
        "created_at": utc_now_iso(),
        "mode": "HINDSIGHT_RECONSTRUCTION",
        "label": "事后重建",
        "is_hindsight": True,
        "note": "离线三维重建可使用后续帧，仅用于事后复盘，不改写录制时的实时 Mono 记录与因果预测。",
        "bounce_frames": bounce_frames,
        "segments": segment_summaries,
        "summary": {
            "total_frames": len(per_frame_3d),
            "valid_3d_frames": valid_3d_count,
            "segment_count": len(segment_summaries),
            "successful_segments": sum(1 for s in segment_summaries if s["success"]),
            "bounce_count": len(bounce_frames),
        },
        "points": hindsight_points,
        "frames": per_frame_3d,
    }
    write_json_atomic(clip_dir / "offline_3d.json", result)
    return result


def merge_review_into_manifest(
    clip_dir: Path,
    review_doc: Dict[str, Any],
    offline_3d_doc: Dict[str, Any],
) -> Dict[str, Any]:
    """Attach TrackNet review & offline 3D results onto manifest.json without mutating live Mono fields."""
    manifest_path = clip_dir / "manifest.json"
    manifest = read_json(manifest_path)

    tn_by_frame = {int(r["frame"]): r for r in review_doc.get("frames", [])}
    d3_by_frame = {int(r["frame"]): r for r in offline_3d_doc.get("frames", [])}

    for row in manifest.get("frames", []):
        fnum = int(row["frame"])
        tn = tn_by_frame.get(fnum)
        if tn is not None:
            row["tracknet"] = {
                "status": tn["tracknet_status"],
                "uv": tn["tracknet_uv"],
                "raw_uv": tn.get("tracknet_raw_uv"),
                "conf": tn["tracknet_conf"],
                "triplet_frames": tn.get("triplet_frames"),
                "comparison": tn["comparison"],
                "distance_px": tn["distance_px"],
                "accepted_uv": tn["accepted_uv"],
                "accepted_source": tn["accepted_source"],
                "decision_rule": tn["decision_rule"],
                "decision_reason": tn["decision_reason"],
            }
        d3 = d3_by_frame.get(fnum)
        if d3 is not None:
            row["offline_3d"] = {
                "position_m": d3["position_m"],
                "velocity_mps": d3.get("velocity_mps"),
                "status": d3["status"],
                "reason": d3["reason"],
                "segment_id": d3.get("segment_id"),
                "reproj_rmse_px": d3.get("reproj_rmse_px"),
                "landing_xz_m": d3.get("landing_xz_m"),
                "is_bounce": bool(d3.get("is_bounce", False)),
                "is_hindsight": True,
            }

    is_real = bool(review_doc.get("is_real_tracknet"))
    manifest["review_status"] = ReviewState.READY
    manifest["review_verified"] = is_real
    manifest["failed_stage"] = None
    manifest["failure_reason"] = None
    manifest["engine_info"] = {
        "is_real_tracknet": is_real,
        "engine_type": review_doc.get("engine_type"),
        "algorithm_label": review_doc.get("algorithm_label"),
        "model_config": review_doc.get("model_config"),
    }
    manifest["review_summary"] = {
        "tracknet": review_doc.get("summary"),
        "offline_3d": offline_3d_doc.get("summary"),
        "segments": offline_3d_doc.get("segments"),
        "bounce_frames": offline_3d_doc.get("bounce_frames"),
    }
    manifest["missing_frames"] = review_doc.get("missing_frames", [])
    manifest["artifacts"] = {
        "mono_realtime": "mono_realtime.json",
        "tracknet_review": "tracknet_review.json",
        "offline_3d": "offline_3d.json",
        "calibration_snapshot": "calibration_snapshot.json",
    }
    manifest["reconstruction"] = {
        "status": "OK" if offline_3d_doc.get("points") else "NO_VALID_SEGMENT",
        "reason": "事后重建（按断轨/触地分段）" if offline_3d_doc.get("points") else "没有满足拟合条件的连续弧段",
        "points": offline_3d_doc.get("points", []),
        "is_hindsight": True,
    }
    write_json_atomic(manifest_path, manifest)
    return manifest


def mark_manifest_unreviewed_or_failed(
    clip_dir: Path,
    status: str,
    failed_stage: Optional[str] = None,
    failure_reason: Optional[str] = None,
) -> None:
    manifest_path = clip_dir / "manifest.json"
    if not manifest_path.is_file():
        return
    try:
        manifest = read_json(manifest_path)
    except Exception:
        return
    manifest["review_status"] = status
    manifest["review_verified"] = False
    manifest["failed_stage"] = failed_stage
    manifest["failure_reason"] = failure_reason
    write_json_atomic(manifest_path, manifest)


def scan_clips_from_disk(recordings_root: Path) -> List[Dict[str, Any]]:
    """Read-only scan of all persisted clip review states under recordings_root."""
    if not recordings_root.is_dir():
        return []
    items: List[Dict[str, Any]] = []
    for entry in recordings_root.iterdir():
        if not entry.is_dir():
            continue
        state_file = entry / "review_state.json"
        if state_file.is_file():
            try:
                items.append(read_json(state_file))
                continue
            except Exception:
                pass
        # Legacy recorded clip without review_state.json -> mark truthfully as UNREVIEWED
        if (entry / "manifest.json").is_file():
            items.append({
                "clip_id": entry.name,
                "state": ReviewState.UNREVIEWED,
                "state_label": STATE_LABELS[ReviewState.UNREVIEWED],
                "review_verified": False,
                "progress": 0.0,
                "processed_frames": 0,
                "total_frames": 0,
                "message": "旧录制片段（未执行 TrackNet 复核）",
                "failed_stage": None,
                "failure_reason": None,
                "replay_url": f"/shot_replay.html?manifest=recordings/{entry.name}/manifest.json",
                "created_at": datetime.fromtimestamp(entry.stat().st_mtime, tz=timezone.utc).isoformat(),
                "updated_at": datetime.fromtimestamp(entry.stat().st_mtime, tz=timezone.utc).isoformat(),
            })
    items.sort(key=lambda x: str(x.get("created_at") or x.get("clip_id") or ""), reverse=True)
    return items


class ReviewJobManager:
    """Sequential (max_workers=1) persisted offline review job queue."""

    def __init__(
        self,
        recordings_root: Path,
        repo_root: Path,
        model_path: Optional[str] = None,
        threads: Optional[int] = None,
        detector_factory: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ):
        self.recordings_root = Path(recordings_root)
        self.repo_root = Path(repo_root)
        self.model_path = model_path
        self.threads = threads
        self.detector_factory = detector_factory

        self._lock = threading.RLock()
        self._queue: queue.Queue[Optional[str]] = queue.Queue()
        self._active_clips: set[str] = set()
        self._states: Dict[str, Dict[str, Any]] = {}
        self._shutdown = False
        self._worker: Optional[threading.Thread] = None

        self._load_persisted_states()
        self._start_worker()

    def _start_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._run_loop, name="ee318-offline-review", daemon=True)
        self._worker.start()

    def _load_persisted_states(self) -> None:
        if not self.recordings_root.is_dir():
            return
        for state in scan_clips_from_disk(self.recordings_root):
            clip_id = str(state["clip_id"])
            # Any in-flight state left over from a previous crashed/restarted server is marked FAILED so user can retry.
            if state.get("state") in {
                ReviewState.PENDING_REVIEW,
                ReviewState.TRACKNET_REVIEWING,
                ReviewState.RECONSTRUCTING_3D,
                ReviewState.SAVING,
            }:
                prev_stage = state.get("state")
                state = dict(state)
                state["state"] = ReviewState.FAILED
                state["state_label"] = STATE_LABELS[ReviewState.FAILED]
                state["failed_stage"] = prev_stage
                state["failure_reason"] = "服务重启中断了进行中的复核任务，请点击重试"
                state["review_verified"] = False
                state["updated_at"] = utc_now_iso()
                clip_dir = self.recordings_root / clip_id
                if (clip_dir / "review_state.json").is_file():
                    write_json_atomic(clip_dir / "review_state.json", state)
                    mark_manifest_unreviewed_or_failed(
                        clip_dir, ReviewState.FAILED, prev_stage, state["failure_reason"]
                    )
            self._states[clip_id] = state

    def _persist_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        clip_id = str(state["clip_id"])
        state = dict(state)
        state["state_label"] = STATE_LABELS.get(state["state"], state["state"])
        state["updated_at"] = utc_now_iso()
        clip_dir = self.recordings_root / clip_id
        if clip_dir.is_dir():
            write_json_atomic(clip_dir / "review_state.json", state)
        self._states[clip_id] = state
        return dict(state)

    def register_clip(
        self,
        clip_id: str,
        state: str = ReviewState.RECORDING,
        source_mode: str = "camera",
        source_label: str = "真实相机",
        total_frames: int = 0,
        message: str = "",
        replay_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            now = utc_now_iso()
            doc = {
                "clip_id": clip_id,
                "state": state,
                "state_label": STATE_LABELS.get(state, state),
                "source_mode": source_mode,
                "source_label": source_label,
                "review_verified": False,
                "is_real_tracknet": None,
                "engine_type": None,
                "algorithm_label": None,
                "progress": 0.0,
                "processed_frames": 0,
                "total_frames": int(total_frames),
                "message": message,
                "failed_stage": None,
                "failure_reason": None,
                "replay_url": replay_url,
                "artifacts": {},
                "summary": None,
                "created_at": self._states.get(clip_id, {}).get("created_at", now),
                "updated_at": now,
            }
            return self._persist_state(doc)

    def update_clip(self, clip_id: str, **updates: Any) -> Dict[str, Any]:
        with self._lock:
            current = dict(self._states.get(clip_id) or self._read_clip_from_disk(clip_id))
            current.update(updates)
            return self._persist_state(current)

    def _read_clip_from_disk(self, clip_id: str) -> Dict[str, Any]:
        clip_dir = self.recordings_root / clip_id
        state_file = clip_dir / "review_state.json"
        if state_file.is_file():
            return read_json(state_file)
        if (clip_dir / "manifest.json").is_file():
            return {
                "clip_id": clip_id,
                "state": ReviewState.UNREVIEWED,
                "state_label": STATE_LABELS[ReviewState.UNREVIEWED],
                "review_verified": False,
                "progress": 0.0,
                "processed_frames": 0,
                "total_frames": 0,
                "message": "未复核",
                "failed_stage": None,
                "failure_reason": None,
                "replay_url": f"/shot_replay.html?manifest=recordings/{clip_id}/manifest.json",
                "created_at": utc_now_iso(),
                "updated_at": utc_now_iso(),
            }
        raise KeyError(f"Clip not found: {clip_id}")

    def get_clip(self, clip_id: str) -> Dict[str, Any]:
        if "/" in clip_id or "\\" in clip_id or ".." in clip_id:
            raise KeyError(f"Invalid clip_id: {clip_id}")
        with self._lock:
            if clip_id in self._states:
                return dict(self._states[clip_id])
            state = self._read_clip_from_disk(clip_id)
            self._states[clip_id] = state
            return dict(state)

    def list_clips(self) -> List[Dict[str, Any]]:
        with self._lock:
            disk_items = scan_clips_from_disk(self.recordings_root)
            merged: Dict[str, Dict[str, Any]] = {str(item["clip_id"]): item for item in disk_items}
            for cid, st in self._states.items():
                merged[cid] = dict(st)
            items = list(merged.values())
            items.sort(key=lambda x: str(x.get("created_at") or x.get("clip_id") or ""), reverse=True)
            return items

    def enqueue(self, clip_id: str) -> Tuple[Dict[str, Any], bool]:
        """Idempotently enqueue a sealed clip for offline review. Returns (clip_state, duplicate)."""
        with self._lock:
            clip_dir = self.recordings_root / clip_id
            if not (clip_dir / "manifest.json").is_file() or not (clip_dir / "mono_realtime.json").is_file():
                raise RuntimeError(f"片段 {clip_id} 尚未完成封存写入，不能启动复核")
            if clip_id in self._active_clips:
                return self.get_clip(clip_id), True
            state = self.update_clip(
                clip_id,
                state=ReviewState.PENDING_REVIEW,
                progress=0.0,
                processed_frames=0,
                failed_stage=None,
                failure_reason=None,
                message="已封存，等待 TrackNet 复核",
                replay_url=f"/shot_replay.html?manifest=recordings/{clip_id}/manifest.json",
            )
            self._active_clips.add(clip_id)
            self._start_worker()
            self._queue.put(clip_id)
            return state, False

    def retry(self, clip_id: str) -> Dict[str, Any]:
        with self._lock:
            current = self.get_clip(clip_id)
            if clip_id in self._active_clips or current.get("state") in ACTIVE_STATES:
                raise RuntimeError(f"片段 {clip_id} 当前状态为 {STATE_LABELS.get(current.get('state'), current.get('state'))}，不能重复提交")
            clip_dir = self.recordings_root / clip_id
            if not (clip_dir / "manifest.json").is_file() or not (clip_dir / "mono_realtime.json").is_file():
                raise RuntimeError(f"片段 {clip_id} 缺少封存的原始记录，无法重试复核")
            state, _ = self.enqueue(clip_id)
            return state

    def get_results(self, clip_id: str) -> Dict[str, Any]:
        state = self.get_clip(clip_id)
        clip_dir = self.recordings_root / clip_id
        out: Dict[str, Any] = {
            "clip": state,
            "artifacts": {},
        }
        for key, fname in [
            ("manifest", "manifest.json"),
            ("mono_realtime", "mono_realtime.json"),
            ("tracknet_review", "tracknet_review.json"),
            ("offline_3d", "offline_3d.json"),
            ("calibration_snapshot", "calibration_snapshot.json"),
        ]:
            fp = clip_dir / fname
            out["artifacts"][key] = {
                "filename": fname,
                "exists": fp.is_file(),
                "url": f"/recordings/{clip_id}/{fname}" if fp.is_file() else None,
            }
            if fp.is_file() and key in ("tracknet_review", "offline_3d"):
                doc = read_json(fp)
                out[key] = {
                    "summary": doc.get("summary"),
                    "is_real_tracknet": doc.get("is_real_tracknet"),
                    "engine_type": doc.get("engine_type"),
                    "algorithm_label": doc.get("algorithm_label"),
                    "model_config": doc.get("model_config"),
                    "mode": doc.get("mode"),
                    "label": doc.get("label"),
                    "segments": doc.get("segments"),
                    "bounce_frames": doc.get("bounce_frames"),
                    "missing_frames": doc.get("missing_frames"),
                }
        return out

    def shutdown(self, timeout: float = 5.0) -> None:
        with self._lock:
            self._shutdown = True
            self._queue.put(None)
        if self._worker is not None:
            self._worker.join(timeout=timeout)

    def _run_loop(self) -> None:
        while True:
            clip_id = self._queue.get()
            if clip_id is None:
                self._queue.task_done()
                return
            try:
                self._execute_job(clip_id)
            finally:
                with self._lock:
                    self._active_clips.discard(clip_id)
                self._queue.task_done()

    def _execute_job(self, clip_id: str) -> None:
        clip_dir = self.recordings_root / clip_id
        current_stage = ReviewState.TRACKNET_REVIEWING
        try:
            mono_doc = read_json(clip_dir / "mono_realtime.json")
            total_frames = len(mono_doc.get("frames") or [])
            self.update_clip(
                clip_id,
                state=ReviewState.TRACKNET_REVIEWING,
                progress=0.02,
                processed_frames=0,
                total_frames=total_frames,
                message="正在执行 TrackNet 灰度模型二维复核…",
            )

            def on_progress(done: int, total: int, note: str) -> None:
                frac = min(0.85, 0.02 + 0.83 * (done / max(1, total)))
                self.update_clip(
                    clip_id,
                    state=ReviewState.TRACKNET_REVIEWING,
                    progress=round(frac, 4),
                    processed_frames=done,
                    total_frames=total,
                    message=f"TrackNet 复核中 {done}/{total} ({note})",
                )

            review_doc = run_tracknet_review(
                clip_dir=clip_dir,
                repo_root=self.repo_root,
                model_path=self.model_path,
                threads=self.threads,
                detector_factory=self.detector_factory,
                progress_cb=on_progress,
            )

            current_stage = ReviewState.RECONSTRUCTING_3D
            self.update_clip(
                clip_id,
                state=ReviewState.RECONSTRUCTING_3D,
                progress=0.9,
                is_real_tracknet=review_doc["is_real_tracknet"],
                engine_type=review_doc["engine_type"],
                algorithm_label=review_doc["algorithm_label"],
                message="正在执行离线重力约束三维重算（事后重建）…",
            )

            offline_3d_doc = run_offline_3d_reconstruction(
                clip_dir=clip_dir,
                repo_root=self.repo_root,
                review_doc=review_doc,
            )

            merge_review_into_manifest(clip_dir, review_doc, offline_3d_doc)

            summary = {
                "tracknet": review_doc.get("summary"),
                "offline_3d": offline_3d_doc.get("summary"),
            }
            done_msg = (
                "复核与事后三维重建完成"
                if review_doc["is_real_tracknet"]
                else f"流程完成（使用 {review_doc['algorithm_label']}，非真实 TrackNet）"
            )
            self.update_clip(
                clip_id,
                state=ReviewState.READY,
                progress=1.0,
                processed_frames=total_frames,
                total_frames=total_frames,
                review_verified=bool(review_doc["is_real_tracknet"]),
                is_real_tracknet=bool(review_doc["is_real_tracknet"]),
                engine_type=review_doc["engine_type"],
                algorithm_label=review_doc["algorithm_label"],
                failed_stage=None,
                failure_reason=None,
                message=done_msg,
                replay_url=f"/shot_replay.html?manifest=recordings/{clip_id}/manifest.json",
                artifacts={
                    "mono_realtime": "mono_realtime.json",
                    "tracknet_review": "tracknet_review.json",
                    "offline_3d": "offline_3d.json",
                    "calibration_snapshot": "calibration_snapshot.json",
                    "manifest": "manifest.json",
                },
                summary=summary,
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            mark_manifest_unreviewed_or_failed(
                clip_dir, ReviewState.FAILED, current_stage, err_msg
            )
            self.update_clip(
                clip_id,
                state=ReviewState.FAILED,
                review_verified=False,
                failed_stage=current_stage,
                failure_reason=err_msg,
                message=f"复核失败（{STATE_LABELS.get(current_stage, current_stage)}）：{err_msg}",
                replay_url=f"/shot_replay.html?manifest=recordings/{clip_id}/manifest.json",
            )
