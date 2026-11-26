#!/usr/bin/env python3
"""
Stage 6 50-Trajectory Synthetic Ablation Study (E0–E4) & Gate G2-a Verifier.

Evaluates the independent and combined contributions of:
  - E0 (Baseline): Global 640x360 resize + static peak thresholding + CV-LK hard fuse (max_coast=3)
  - E1 (+Ext A): AdaptiveRoiManager (384x216 -> 640x360 raw crop) + static peak + max_coast=3
  - E2 (+Ext B): E1 + KinematicEkfTracker (6D ballistic EKF, Mahalanobis gating, 15-frame coasting)
  - E3 (+Ext C): E2 + StreakMomentDecoder (dynamic tau_dyn, connected-component 2nd-moment centroid & collinearity)
  - E4 (+Ext D): E3 + CourtGeometryFilter (3D Ray-AABB Slab test, ground forwardness, D_perp <= 0.20m)

Generates structured JSON metrics and Markdown summary report under docs/results_summary/.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive_roi import AdaptiveRoiManager, RoiState
from src.camera_geometry import CameraModel
from src.court_geometry import CourtBounds, CourtGeometryFilter
from src.ekf_tracker import KinematicEkfTracker
from src.streak_decoder import StreakMomentDecoder
from src.trajectory_fitter import GravityTrajectoryFitter
from src.trajectory_simulator import ProjectileTruth, simulate_monocular_trajectory


BALL_RADIUS_M = 0.0335
RESOLUTION_ORIG = (1280, 720)  # (W, H) matching LRCP V720P
HEATMAP_SHAPE = (360, 640)     # (H, W) TrackNet standard output
BASE_ROI_SIZE = (216, 384)     # (H, W) 16:9 crop -> 3.33x sampling gain on 720p
EXPOSURE_S = 1.0 / 60.0        # Motion-blur shutter integration window


@dataclass
class DistractorSpec:
    """Synthetic false-positive distractor injected on a frame."""

    kind: str  # "court_clutter" or "out_of_court"
    uv_orig: Tuple[float, float]
    world_point: np.ndarray
    intensity: float
    sigma_major: float
    sigma_minor: float
    angle_rad: float


@dataclass
class TrajectoryScenario:
    """Single deterministic synthetic evaluation scenario."""

    traj_id: int
    truth: ProjectileTruth
    timestamps: np.ndarray
    positions_world: np.ndarray
    pixels_clean: np.ndarray
    depths_zc: np.ndarray
    pixel_velocities: np.ndarray
    occluded_mask: np.ndarray
    distractors_by_frame: Dict[int, List[DistractorSpec]]
    landing_point_gt: np.ndarray
    landing_time_gt: float


@dataclass
class TrackerFrameOutcome:
    """Recorded tracker output for one frame."""

    det_uv: Optional[Tuple[float, float]]
    accepted_into_track: bool
    is_tp: bool
    is_fp: bool
    err_px: Optional[float]
    signed_along_err_px: Optional[float]
    distractors_in_view: int
    distractors_rejected: int
    track_broke: bool
    track_segment_id: int
    est_3d: Optional[np.ndarray]


def create_ablation_camera() -> CameraModel:
    """
    Create calibrated elevated sideline court camera (1280x720) positioned strictly
    outside CourtBounds(-6..6, 0..8, -15..15) so monocular depth observability
    and out-of-court AABB ray rejection are both physically faithful.
    """
    w, h = RESOLUTION_ORIG
    K = np.array(
        [
            [1000.0, 0.0, w / 2.0],
            [0.0, 1000.0, h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    D = np.array([-0.10, 0.03, 0.0, 0.0, 0.0], dtype=np.float64)
    return CameraModel.from_look_at(
        camera_pos_world=[11.5, 4.2, -2.5],
        target_world=[-1.0, 1.0, 4.0],
        camera_matrix=K,
        dist_coeffs=D,
        resolution=RESOLUTION_ORIG,
    )


def generate_benchmark_scenarios(
    num_trajectories: int = 50,
    seed: int = 42,
    fps: float = 30.0,
) -> Tuple[CameraModel, List[TrajectoryScenario]]:
    """
    Generate deterministic synthetic tennis ball trajectories spanning near/mid/far court,
    high-speed exposure streaks, 4-10 frame mid-flight occlusions, and court/out-of-court distractors.
    """
    rng = np.random.default_rng(seed)
    camera = create_ablation_camera()
    bounds = CourtBounds(-6.0, 6.0, 0.0, 8.0, -15.0, 15.0)
    gf_helper = CourtGeometryFilter.from_camera_model(camera, bounds=bounds)
    scenarios: List[TrajectoryScenario] = []

    dt = 1.0 / fps
    attempts = 0
    while len(scenarios) < num_trajectories and attempts < num_trajectories * 40:
        attempts += 1
        idx = len(scenarios)

        x0 = float(rng.uniform(1.5, 4.0))
        y0 = float(rng.uniform(1.2, 2.2))
        z0 = float(rng.uniform(-4.5, -0.5))
        vx = float(rng.uniform(-6.5, -3.5))
        vy = float(rng.uniform(4.2, 6.2))
        vz = float(rng.uniform(8.0, 12.5))

        truth = ProjectileTruth(
            p0_world=np.array([x0, y0, z0], dtype=np.float64),
            v0_world=np.array([vx, vy, vz], dtype=np.float64),
            t0=0.0,
            gravity=9.81,
            ground_y=0.0,
        )
        t_land = truth.landing_time()
        if t_land is None or t_land < 0.95 or t_land > 2.0:
            continue
        p_land = truth.landing_point()
        if p_land is None:
            continue

        sim = simulate_monocular_trajectory(
            truth=truth,
            camera=camera,
            fps=fps,
            pixel_noise_std=0.0,
            dropout_rate=0.0,
            rng_seed=seed + attempts,
        )
        n_frames = len(sim.timestamps_true)
        if n_frames < 28:
            continue

        pts_w = sim.positions_world
        in_aabb = (
            np.all(pts_w[:, 0] >= bounds.x_min + 0.25)
            and np.all(pts_w[:, 0] <= bounds.x_max - 0.25)
            and np.all(pts_w[:, 1] >= bounds.y_min)
            and np.all(pts_w[:, 1] <= bounds.y_max - 0.25)
            and np.all(pts_w[:, 2] >= bounds.z_min + 0.25)
            and np.all(pts_w[:, 2] <= bounds.z_max - 0.25)
        )
        if not in_aabb or not np.all(sim.in_bounds_mask):
            continue

        px_clean = sim.pixels_clean
        if (
            np.any(px_clean[:, 0] < 40.0)
            or np.any(px_clean[:, 0] > RESOLUTION_ORIG[0] - 40.0)
            or np.any(px_clean[:, 1] < 40.0)
            or np.any(px_clean[:, 1] > RESOLUTION_ORIG[1] - 40.0)
        ):
            continue

        cam_pts = (camera.R @ pts_w.T + camera.tvec).T
        depths_zc = cam_pts[:, 2].astype(np.float64)
        if np.any(depths_zc < 6.0) or np.max(depths_zc) < 16.5:
            continue

        px_vel = np.zeros_like(px_clean)
        px_vel[1:-1] = (px_clean[2:] - px_clean[:-2]) / (2.0 * dt)
        px_vel[0] = (px_clean[1] - px_clean[0]) / dt
        px_vel[-1] = (px_clean[-1] - px_clean[-2]) / dt

        # Mid-flight occlusion of 4-10 consecutive frames after 6 warm-up + 4 EKF settling frames
        occ_len = 4 + (idx % 7)  # 4..10 inclusive
        occ_start = min(max(10, n_frames // 3), max(10, n_frames - occ_len - 8))
        if occ_start + occ_len > n_frames - 6:
            continue
        occ_mask = np.zeros(n_frames, dtype=bool)
        occ_mask[occ_start : occ_start + occ_len] = True

        # Inject court clutter & out-of-court distractors after warm-up (f >= 8)
        distractors_by_frame: Dict[int, List[DistractorSpec]] = {}
        for f_idx in range(8, n_frames):
            frame_distractors: List[DistractorSpec] = []
            if occ_mask[f_idx] or (rng.random() < 0.35):
                dx = float(rng.uniform(-0.35, 0.35))
                dy = float(rng.uniform(-0.80, -0.25))
                dz = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.95, 1.85))
                d_world = pts_w[f_idx] + np.array([dx, dy, dz], dtype=np.float64)
                d_world[1] = max(0.08, d_world[1])
                d_uv, d_front, d_bounds = camera.project_points(d_world.reshape(1, 3), return_visibility=True)
                if d_front[0] and d_bounds[0]:
                    d_ray = gf_helper.lift_ray(float(d_uv[0, 0]), float(d_uv[0, 1]))
                    off_ray_m, _ = gf_helper.point_to_ray_distance(pts_w[f_idx], d_ray)
                    if off_ray_m >= 0.65:
                        v_dir = px_vel[f_idx]
                        v_angle = math.atan2(float(v_dir[1]), float(v_dir[0]))
                        ortho_angle = v_angle + float(rng.choice([-1.0, 1.0])) * math.radians(float(rng.uniform(55.0, 90.0)))
                        if f_idx % 3 == 0:
                            sig_maj, sig_min = 2.0, 1.8
                        else:
                            sig_maj = float(rng.uniform(3.0, 4.6))
                            sig_min = float(rng.uniform(1.1, 1.6))
                        frame_distractors.append(
                            DistractorSpec(
                                kind="court_clutter",
                                uv_orig=(float(d_uv[0, 0]), float(d_uv[0, 1])),
                                world_point=d_world,
                                intensity=float(rng.uniform(175.0, 220.0)),
                                sigma_major=sig_maj,
                                sigma_minor=sig_min,
                                angle_rad=ortho_angle,
                            )
                        )

            if rng.random() < 0.25:
                sky_pt = np.array(
                    [
                        float(rng.uniform(4.2, 6.2)),
                        float(rng.uniform(9.5, 12.2)),
                        float(rng.uniform(-4.5, 3.0)),
                    ],
                    dtype=np.float64,
                )
                s_uv, s_front, s_bounds = camera.project_points(sky_pt.reshape(1, 3), return_visibility=True)
                if s_front[0] and s_bounds[0]:
                    # Verify ray genuinely misses court AABB before injecting
                    if not gf_helper.validate_candidate(float(s_uv[0, 0]), float(s_uv[0, 1])).valid:
                        frame_distractors.append(
                            DistractorSpec(
                                kind="out_of_court",
                                uv_orig=(float(s_uv[0, 0]), float(s_uv[0, 1])),
                                world_point=sky_pt,
                                intensity=float(rng.uniform(180.0, 225.0)),
                                sigma_major=2.1,
                                sigma_minor=1.7,
                                angle_rad=0.0,
                            )
                        )

            if frame_distractors:
                distractors_by_frame[f_idx] = frame_distractors

        scenarios.append(
            TrajectoryScenario(
                traj_id=idx,
                truth=truth,
                timestamps=sim.timestamps_true,
                positions_world=pts_w,
                pixels_clean=px_clean,
                depths_zc=depths_zc,
                pixel_velocities=px_vel,
                occluded_mask=occ_mask,
                distractors_by_frame=distractors_by_frame,
                landing_point_gt=p_land,
                landing_time_gt=t_land,
            )
        )

    if len(scenarios) < num_trajectories:
        raise RuntimeError(f"Generated {len(scenarios)}/{num_trajectories} valid court trajectories.")
    return camera, scenarios


def _paint_oriented_gaussian(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    amplitude: float,
    sigma_x: float,
    sigma_y: float,
    angle_rad: float,
) -> None:
    """Paint an oriented 2D Gaussian onto a tight local bounding slice of canvas (max blend)."""
    H, W = canvas.shape
    rad = int(math.ceil(3.5 * max(sigma_x, sigma_y))) + 1
    x0 = max(0, int(math.floor(cx)) - rad)
    x1 = min(W, int(math.ceil(cx)) + rad + 1)
    y0 = max(0, int(math.floor(cy)) - rad)
    y1 = min(H, int(math.ceil(cy)) + rad + 1)
    if x0 >= x1 or y0 >= y1:
        return

    xs = np.arange(x0, x1, dtype=np.float32) - np.float32(cx)
    ys = np.arange(y0, y1, dtype=np.float32) - np.float32(cy)
    gx, gy = np.meshgrid(xs, ys)

    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    xr = c * gx + s * gy
    yr = -s * gx + c * gy
    patch = np.float32(amplitude) * np.exp(
        -0.5 * ((xr / np.float32(max(sigma_x, 0.35))) ** 2 + (yr / np.float32(max(sigma_y, 0.35))) ** 2)
    )
    np.maximum(canvas[y0:y1, x0:x1], patch, out=canvas[y0:y1, x0:x1])


def _paint_shutter_streak(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    vx_view: float,
    vy_view: float,
    exposure_s: float,
    sigma_spot: float,
    amplitude: float,
    n_samples: int = 11,
) -> None:
    """
    Render discrete shutter-integrated motion-blur streak by averaging N isotropic Gaussian
    exposures over [-tau/2, +tau/2], producing a physically accurate flat-top streak ridge.
    """
    H, W = canvas.shape
    dx_half = 0.5 * vx_view * exposure_s
    dy_half = 0.5 * vy_view * exposure_s
    rad = int(math.ceil(3.5 * sigma_spot)) + 1

    x0 = max(0, int(math.floor(cx - abs(dx_half))) - rad)
    x1 = min(W, int(math.ceil(cx + abs(dx_half))) + rad + 1)
    y0 = max(0, int(math.floor(cy - abs(dy_half))) - rad)
    y1 = min(H, int(math.ceil(cy + abs(dy_half))) + rad + 1)
    if x0 >= x1 or y0 >= y1:
        return

    xs = np.arange(x0, x1, dtype=np.float32)
    ys = np.arange(y0, y1, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)

    inv_2s2 = np.float32(-0.5 / max(sigma_spot, 0.4) ** 2)
    acc = np.zeros_like(gx, dtype=np.float32)
    for alpha in np.linspace(-1.0, 1.0, n_samples):
        sx = np.float32(cx + alpha * dx_half)
        sy = np.float32(cy + alpha * dy_half)
        acc += np.exp(((gx - sx) ** 2 + (gy - sy) ** 2) * inv_2s2)

    peak = float(np.max(acc))
    if peak > 1e-6:
        acc *= np.float32(amplitude / peak)
        np.maximum(canvas[y0:y1, x0:x1], acc, out=canvas[y0:y1, x0:x1])


def _orig_to_heatmap(
    uv_orig: Tuple[float, float],
    roi_bbox: Tuple[int, int, int, int],
    heatmap_shape: Tuple[int, int] = HEATMAP_SHAPE,
) -> Tuple[float, float]:
    """Forward affine projection from raw 1280x720 coordinate into (640, 360) view."""
    u1, v1, w_box, h_box = roi_bbox
    H_hm, W_hm = heatmap_shape
    lx = (uv_orig[0] - float(u1)) * (float(W_hm) / float(w_box))
    ly = (uv_orig[1] - float(v1)) * (float(H_hm) / float(h_box))
    return lx, ly


def render_synthetic_heatmap(
    scenario: TrajectoryScenario,
    frame_idx: int,
    camera: CameraModel,
    roi_bbox: Tuple[int, int, int, int],
    rng: np.random.Generator,
    exposure_s: float = EXPOSURE_S,
    noise_std_hm: float = 12.0,
    sensor_noise_px: float = 0.5,
) -> Tuple[np.ndarray, int]:
    """
    Render a physically faithful 360x640 heatmap for the given ROI/global view.
    Returns (heatmap_float32, num_distractors_visible_in_view).
    """
    H_hm, W_hm = HEATMAP_SHAPE
    heatmap = np.zeros((H_hm, W_hm), dtype=np.float32)
    u1, v1, w_box, h_box = roi_bbox
    zoom_x = float(W_hm) / float(w_box)
    fx = float(camera.camera_matrix[0, 0])

    if not scenario.occluded_mask[frame_idx]:
        uv_c = scenario.pixels_clean[frame_idx]
        vx, vy = scenario.pixel_velocities[frame_idx]
        zc = float(scenario.depths_zc[frame_idx])

        r_view = max(0.45, (BALL_RADIUS_M * fx / zc) * zoom_x)
        res_attenuation = (r_view ** 3) / (r_view ** 3 + 1.05 ** 3)

        v_mag_orig = math.hypot(float(vx), float(vy))
        streak_orig = v_mag_orig * exposure_s

        dilution = 1.0 / (1.0 + 0.042 * max(0.0, streak_orig - 6.0))
        base_amp = 250.0 * res_attenuation * dilution

        jx = float(rng.normal(0.0, sensor_noise_px))
        jy = float(rng.normal(0.0, sensor_noise_px))
        u_mid = float(uv_c[0]) + jx
        v_mid = float(uv_c[1]) + jy

        lx_mid, ly_mid = _orig_to_heatmap((u_mid, v_mid), roi_bbox)
        if -15.0 <= lx_mid < W_hm + 15.0 and -15.0 <= ly_mid < H_hm + 15.0:
            sigma_spot = max(1.3, 0.70 * r_view)
            _paint_shutter_streak(
                heatmap,
                lx_mid,
                ly_mid,
                vx_view=float(vx) * zoom_x,
                vy_view=float(vy) * zoom_x,
                exposure_s=exposure_s,
                sigma_spot=sigma_spot,
                amplitude=base_amp,
                n_samples=11,
            )

    in_view_distractors = 0
    for dist_spec in scenario.distractors_by_frame.get(frame_idx, []):
        dx_hm, dy_hm = _orig_to_heatmap(dist_spec.uv_orig, roi_bbox)
        if 4.0 <= dx_hm < W_hm - 4.0 and 4.0 <= dy_hm < H_hm - 4.0:
            in_view_distractors += 1
            _paint_oriented_gaussian(
                heatmap,
                dx_hm,
                dy_hm,
                amplitude=dist_spec.intensity,
                sigma_x=dist_spec.sigma_major * (zoom_x / 0.5),
                sigma_y=dist_spec.sigma_minor * (zoom_x / 0.5),
                angle_rad=dist_spec.angle_rad,
            )

    if noise_std_hm > 0.0:
        heatmap += rng.normal(0.0, noise_std_hm, size=(H_hm, W_hm)).astype(np.float32)
    np.clip(heatmap, 0.0, 255.0, out=heatmap)
    return heatmap, in_view_distractors


def _decode_static_peak(
    heatmap: np.ndarray,
    thresh: float = 100.0,
) -> Optional[Tuple[float, float, float]]:
    """Baseline global single-point peak decoder using cv2.minMaxLoc."""
    _, max_val, _, max_loc = cv2.minMaxLoc(heatmap)
    if float(max_val) < float(thresh):
        return None
    return float(max_loc[0]), float(max_loc[1]), float(max_val)


def _signed_along_error(
    det_uv: Tuple[float, float],
    true_uv: np.ndarray,
    vel_px: np.ndarray,
) -> float:
    """Signed projection of 2D localization error onto motion direction unit vector."""
    vx, vy = float(vel_px[0]), float(vel_px[1])
    mag = math.hypot(vx, vy)
    if mag < 1e-6:
        return math.hypot(det_uv[0] - float(true_uv[0]), det_uv[1] - float(true_uv[1]))
    ux, uy = vx / mag, vy / mag
    return (det_uv[0] - float(true_uv[0])) * ux + (det_uv[1] - float(true_uv[1])) * uy


def _eval_track_trajectory(
    camera: CameraModel,
    scenario: TrajectoryScenario,
    outcomes: List[TrackerFrameOutcome],
    config_name: str,
) -> Dict[str, Optional[float]]:
    """
    Evaluate 2D detection metrics, fragmentation, high-speed jitter, 3D RMSE,
    and landing prediction RMSE + lead time from frame outcomes.
    """
    non_occ = [i for i in range(len(outcomes)) if not scenario.occluded_mask[i]]
    tp_frames = sum(1 for i in non_occ if outcomes[i].is_tp)
    fn_frames = len(non_occ) - tp_frames
    fp_frames = sum(1 for o in outcomes if o.is_fp)

    far_indices = [i for i in non_occ if scenario.depths_zc[i] >= 16.0]
    far_tp = sum(1 for i in far_indices if outcomes[i].is_tp)

    total_distractors = sum(o.distractors_in_view for o in outcomes)
    rejected_distractors = sum(o.distractors_rejected for o in outcomes)

    high_speed_errs = [
        outcomes[i].signed_along_err_px
        for i in non_occ
        if i >= 2
        and outcomes[i].signed_along_err_px is not None
        and outcomes[i].is_tp
        and (math.hypot(float(scenario.pixel_velocities[i, 0]), float(scenario.pixel_velocities[i, 1])) * EXPOSURE_S) >= 10.0
    ]
    jitter_std = float(np.std(high_speed_errs)) if len(high_speed_errs) >= 2 else None

    occ_indices = np.where(scenario.occluded_mask)[0]
    track_fragmented = any(outcomes[int(i)].track_broke for i in range(int(occ_indices[0]), len(outcomes)))

    seg_obs: Dict[int, List[Tuple[float, Tuple[float, float]]]] = {}
    for i, out in enumerate(outcomes):
        if out.accepted_into_track and out.det_uv is not None and out.track_segment_id >= 0:
            seg_obs.setdefault(out.track_segment_id, []).append(
                (float(scenario.timestamps[i]), out.det_uv)
            )

    rmse_3d: Optional[float] = None
    rmse_land: Optional[float] = None
    lead_time_s: Optional[float] = None

    if seg_obs:
        best_seg = max(seg_obs.values(), key=len)
        if len(best_seg) >= 4:
            ts_seg = np.array([p[0] for p in best_seg], dtype=np.float64)
            uv_seg = np.array([p[1] for p in best_seg], dtype=np.float64)
            fitter = GravityTrajectoryFitter(
                gravity=9.81,
                ground_y=0.0,
                min_observations=4,
                min_time_span_s=0.05,
                max_reproj_rmse_px=35.0,
            )
            fit_res = fitter.fit_from_pixels(ts_seg, uv_seg, camera_model=camera)
            if fit_res.success and fit_res.landing_point is not None:
                pred_3d = fit_res.position_at(scenario.timestamps)
                if pred_3d is not None and np.all(np.isfinite(pred_3d)):
                    rmse_3d = float(np.sqrt(np.mean(np.sum((pred_3d - scenario.positions_world) ** 2, axis=1))))
                dx = float(fit_res.landing_point[0] - scenario.landing_point_gt[0])
                dz = float(fit_res.landing_point[2] - scenario.landing_point_gt[2])
                rmse_land = math.hypot(dx, dz)

            if rmse_land is not None and rmse_land <= 0.15 and len(best_seg) >= 6:
                earliest_stable_t = float(ts_seg[-1])
                for k in range(len(best_seg) - 6, 4, -6):
                    sub_fit = fitter.fit_from_pixels(ts_seg[:k], uv_seg[:k], camera_model=camera)
                    if not sub_fit.success or sub_fit.landing_point is None:
                        break
                    err_k = math.hypot(
                        float(sub_fit.landing_point[0] - scenario.landing_point_gt[0]),
                        float(sub_fit.landing_point[2] - scenario.landing_point_gt[2]),
                    )
                    if err_k > 0.15:
                        break
                    earliest_stable_t = float(ts_seg[k - 1])
                lead_time_s = max(0.0, float(scenario.landing_time_gt - earliest_stable_t))

    return {
        "config": config_name,
        "tp": tp_frames,
        "fn": fn_frames,
        "fp": fp_frames,
        "far_tp": far_tp,
        "far_total": len(far_indices),
        "total_distractors": total_distractors,
        "rejected_distractors": rejected_distractors,
        "fragmented": 1.0 if track_fragmented else 0.0,
        "jitter_std_px": jitter_std,
        "rmse_3d_m": rmse_3d,
        "rmse_land_m": rmse_land,
        "lead_time_s": lead_time_s,
    }


def _run_e0_or_e1(
    camera: CameraModel,
    scenario: TrajectoryScenario,
    use_ext_a: bool,
    rng: np.random.Generator,
) -> List[TrackerFrameOutcome]:
    """Run E0 (global baseline) or E1 (+AdaptiveRoiManager, 2D CV + hard fuse max_coast=3)."""
    roi_mgr = AdaptiveRoiManager(
        orig_shape=(RESOLUTION_ORIG[1], RESOLUTION_ORIG[0]),
        target_shape=HEATMAP_SHAPE,
        base_roi_size=BASE_ROI_SIZE,
        max_consecutive_misses=3,
        max_coast_frames=3,
        edge_margin_ratio=0.05,
    )
    dt = float(scenario.timestamps[1] - scenario.timestamps[0])
    outcomes: List[TrackerFrameOutcome] = []

    lk_pos: Optional[np.ndarray] = None
    lk_vel: np.ndarray = np.zeros(2, dtype=np.float64)
    lk_miss = 0
    warmup_pts: List[np.ndarray] = []
    seg_id = 0

    for i in range(len(scenario.timestamps)):
        pred_uv = None
        if use_ext_a and roi_mgr.state == RoiState.FINE_ROI_TRACK and lk_pos is not None:
            pred = lk_pos + lk_vel * dt
            pred_uv = (float(pred[0]), float(pred[1]))
            bbox = roi_mgr.compute_roi_bbox(pred_uv)
        else:
            bbox = (0, 0, RESOLUTION_ORIG[0], RESOLUTION_ORIG[1])

        hm, n_dist = render_synthetic_heatmap(scenario, i, camera, bbox, rng)
        peak = _decode_static_peak(hm, thresh=100.0)

        det_global: Optional[Tuple[float, float]] = None
        accepted = False
        is_tp = False
        is_fp = False
        err_px: Optional[float] = None
        along_err: Optional[float] = None
        track_broke = False
        dist_rejected = n_dist

        if peak is not None:
            det_global = roi_mgr.map_to_global((peak[0], peak[1]), bbox)
            true_uv = scenario.pixels_clean[i]
            err_true = math.hypot(det_global[0] - float(true_uv[0]), det_global[1] - float(true_uv[1]))

            gate_ok = True
            if lk_pos is not None:
                pred_2d = lk_pos + lk_vel * dt
                if math.hypot(det_global[0] - pred_2d[0], det_global[1] - pred_2d[1]) > 85.0:
                    gate_ok = False

            if gate_ok:
                accepted = True
                if not scenario.occluded_mask[i] and err_true <= 14.0:
                    is_tp = True
                    err_px = err_true
                    along_err = _signed_along_error(det_global, true_uv, scenario.pixel_velocities[i])
                else:
                    is_fp = True
                    dist_rejected = max(0, n_dist - 1)

                new_pos = np.array(det_global, dtype=np.float64)
                if lk_pos is not None:
                    lk_vel = (new_pos - lk_pos) / dt
                lk_pos = new_pos
                lk_miss = 0
                warmup_pts.append(new_pos)
            else:
                lk_miss += 1
        else:
            lk_miss += 1

        if use_ext_a:
            roi_mgr.update_fsm(
                detected=accepted,
                pos_cov_trace=0.02 if len(warmup_pts) >= 3 else 0.2,
                center_pred=pred_uv,
                roi_width=bbox[2],
                obs_uv=det_global if accepted else None,
                dt=dt,
                mahalanobis_ok=accepted,
                ekf_initialized=len(warmup_pts) >= 3,
            )

        if lk_pos is not None and lk_miss > 3:
            lk_pos = None
            lk_vel = np.zeros(2, dtype=np.float64)
            warmup_pts.clear()
            if use_ext_a:
                roi_mgr.reset()
            seg_id += 1
            track_broke = True

        outcomes.append(
            TrackerFrameOutcome(
                det_uv=det_global if accepted else None,
                accepted_into_track=accepted,
                is_tp=is_tp,
                is_fp=is_fp,
                err_px=err_px,
                signed_along_err_px=along_err,
                distractors_in_view=n_dist,
                distractors_rejected=dist_rejected,
                track_broke=track_broke,
                track_segment_id=seg_id if accepted else -1,
                est_3d=None,
            )
        )

    return outcomes


def _run_ekf_pipeline(
    camera: CameraModel,
    scenario: TrajectoryScenario,
    use_ext_c: bool,
    use_ext_d: bool,
    rng: np.random.Generator,
) -> List[TrackerFrameOutcome]:
    """Run E2 (+Ext B), E3 (+Ext C), or E4 (+Ext D full system)."""
    roi_mgr = AdaptiveRoiManager(
        orig_shape=(RESOLUTION_ORIG[1], RESOLUTION_ORIG[0]),
        target_shape=HEATMAP_SHAPE,
        base_roi_size=BASE_ROI_SIZE,
        n_init=6,
        pos_trace_lock_threshold=10.0,
        pos_trace_degrade_threshold=20.0,
        pos_trace_reset_threshold=25.0,
        max_consecutive_misses=12,
        max_coast_frames=15,
        edge_margin_ratio=0.05,
    )
    ekf = KinematicEkfTracker.from_camera_model(
        camera,
        sigma_a=1.5,
        sigma_pix=2.0,
        max_coast_frames=15,
        pos_trace_reset_threshold=25.0,
    )
    decoder = StreakMomentDecoder()
    geom_filter = CourtGeometryFilter.from_camera_model(camera, max_ray_dist_m=0.20)

    dt = float(scenario.timestamps[1] - scenario.timestamps[0])
    warmup_ts: List[float] = []
    warmup_uv: List[Tuple[float, float]] = []
    seg_id = 0
    outcomes: List[TrackerFrameOutcome] = []

    for i in range(len(scenario.timestamps)):
        pred_uv: Optional[Tuple[float, float]] = None
        pred_vel_px = np.zeros(2, dtype=np.float64)
        pred_3d: Optional[np.ndarray] = None

        if ekf.initialized:
            ekf.predict(dt)
            uv_arr, _, zc = ekf.project_state()
            if zc > 0.2:
                pred_uv = (float(uv_arr[0]), float(uv_arr[1]))
            pred_vel_px = ekf.predict_pixel_velocity()
            pred_3d = ekf.x[0:3].copy()

        if roi_mgr.state == RoiState.FINE_ROI_TRACK and pred_uv is not None:
            p_img = ekf.project_covariance_to_pixels()
            sig_u = math.sqrt(max(0.0, float(p_img[0, 0])))
            sig_v = math.sqrt(max(0.0, float(p_img[1, 1])))
            box_w, box_h = roi_mgr.compute_adaptive_box(
                sigma_u=sig_u,
                sigma_v=sig_v,
                v_px=float(np.linalg.norm(pred_vel_px)),
                dt=dt,
            )
            bbox = roi_mgr.compute_roi_bbox(pred_uv, roi_size=(box_w, box_h))
        else:
            bbox = (0, 0, RESOLUTION_ORIG[0], RESOLUTION_ORIG[1])

        hm, n_dist = render_synthetic_heatmap(scenario, i, camera, bbox, rng)

        candidates_global: List[Tuple[float, float, float]] = []
        if not use_ext_c:
            mask_static = (hm >= 100.0).astype(np.uint8)
            num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mask_static, connectivity=8)
            for lbl in range(1, num_lbl):
                x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
                y0 = int(stats[lbl, cv2.CC_STAT_TOP])
                bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
                bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
                sub_lbl = labels[y0 : y0 + bh, x0 : x0 + bw]
                sub_hm = hm[y0 : y0 + bh, x0 : x0 + bw]
                comp = np.where(sub_lbl == lbl, sub_hm, -1.0)
                _, mv, _, ml = cv2.minMaxLoc(comp)
                if float(mv) >= 100.0:
                    gx, gy = roi_mgr.map_to_global((float(ml[0] + x0), float(ml[1] + y0)), bbox)
                    candidates_global.append((gx, gy, float(mv)))
            candidates_global.sort(key=lambda c: c[2], reverse=True)
        else:
            scale_x = float(HEATMAP_SHAPE[1]) / float(bbox[2])
            scale_y = float(HEATMAP_SHAPE[0]) / float(bbox[3])
            if ekf.initialized:
                v_view = np.array([pred_vel_px[0] * scale_x, pred_vel_px[1] * scale_y], dtype=np.float64)
            elif len(warmup_uv) >= 2:
                vx_w = (warmup_uv[-1][0] - warmup_uv[-2][0]) / dt
                vy_w = (warmup_uv[-1][1] - warmup_uv[-2][1]) / dt
                v_view = np.array([vx_w * scale_x, vy_w * scale_y], dtype=np.float64)
            else:
                v_view = None
            cands_local, _ = decoder.decode_candidates(hm, velocity_px=v_view)
            for cand in cands_local:
                if cand.collinearity_ok:
                    gx, gy = roi_mgr.map_to_global(cand.center, bbox)
                    candidates_global.append((gx, gy, cand.max_conf))

        if use_ext_d and candidates_global:
            filtered: List[Tuple[float, float, float]] = []
            for gx, gy, conf in candidates_global:
                sigma_3d_perp = 0.0
                if ekf.initialized:
                    d_w = geom_filter.lift_ray(gx, gy)
                    P_pos = ekf.P[0:3, 0:3]
                    var_perp = max(0.0, float(np.trace(P_pos) - float(d_w @ P_pos @ d_w)))
                    sigma_3d_perp = min(0.21, math.sqrt(var_perp / 2.0))
                g_res = geom_filter.validate_candidate(
                    gx,
                    gy,
                    P_pred_3d=pred_3d if ekf.initialized else None,
                    sigma_3d=sigma_3d_perp,
                )
                if g_res.valid:
                    filtered.append((gx, gy, conf))
            candidates_global = filtered

        if candidates_global and pred_uv is not None:
            candidates_global.sort(key=lambda c: math.hypot(c[0] - pred_uv[0], c[1] - pred_uv[1]))

        chosen_uv: Optional[Tuple[float, float]] = None
        accepted = False
        is_tp = False
        is_fp = False
        err_px: Optional[float] = None
        along_err: Optional[float] = None
        track_broke = False
        dist_rejected = n_dist

        if not ekf.initialized:
            if candidates_global:
                gx, gy, _ = candidates_global[0]
                chosen_uv = (gx, gy)
                warmup_ts.append(float(scenario.timestamps[i]))
                warmup_uv.append(chosen_uv)
                accepted = True
                if len(warmup_ts) >= 6:
                    ok, _ = ekf.initialize_from_observations(
                        warmup_ts,
                        np.asarray(warmup_uv, dtype=np.float64),
                        camera_model=camera,
                        resolution=RESOLUTION_ORIG,
                    )
            else:
                warmup_ts.clear()
                warmup_uv.clear()
        else:
            if not use_ext_c:
                sigma_curr = 2.5 if ekf.coast_count > 0 else 3.5
            else:
                sigma_curr = 2.0 if ekf.coast_count > 0 else 2.5
            for gx, gy, _ in candidates_global:
                upd = ekf.update_detailed(gx, gy, sigma_pix_curr=sigma_curr)
                if upd.accepted:
                    chosen_uv = (gx, gy)
                    accepted = True
                    break
            if not accepted:
                coast_ok, _ = ekf.coast()
                if not coast_ok:
                    track_broke = True
                    seg_id += 1
                    warmup_ts.clear()
                    warmup_uv.clear()

        if chosen_uv is not None:
            true_uv = scenario.pixels_clean[i]
            err_true = math.hypot(chosen_uv[0] - float(true_uv[0]), chosen_uv[1] - float(true_uv[1]))
            if not scenario.occluded_mask[i] and err_true <= 14.0:
                is_tp = True
                err_px = err_true
                along_err = _signed_along_error(chosen_uv, true_uv, scenario.pixel_velocities[i])
            else:
                is_fp = True
                dist_rejected = max(0, n_dist - 1)

        roi_mgr.update_fsm(
            detected=bool(candidates_global),
            pos_cov_trace=ekf.pos_cov_trace() if ekf.initialized else None,
            center_pred=pred_uv,
            roi_width=bbox[2],
            obs_uv=chosen_uv,
            dt=dt,
            mahalanobis_ok=accepted,
            ekf_initialized=ekf.initialized,
        )

        outcomes.append(
            TrackerFrameOutcome(
                det_uv=chosen_uv if accepted else None,
                accepted_into_track=accepted,
                is_tp=is_tp,
                is_fp=is_fp,
                err_px=err_px,
                signed_along_err_px=along_err,
                distractors_in_view=n_dist,
                distractors_rejected=dist_rejected,
                track_broke=track_broke,
                track_segment_id=seg_id if accepted else -1,
                est_3d=ekf.x[0:3].copy() if ekf.initialized else None,
            )
        )

    return outcomes


def _aggregate_config_metrics(
    config_name: str,
    per_traj: List[Dict[str, Optional[float]]],
) -> Dict[str, float]:
    """Aggregate trajectory metrics into global config KPIs."""
    tp = sum(int(r["tp"] or 0) for r in per_traj)
    fn = sum(int(r["fn"] or 0) for r in per_traj)
    fp = sum(int(r["fp"] or 0) for r in per_traj)
    far_tp = sum(int(r["far_tp"] or 0) for r in per_traj)
    far_total = sum(int(r["far_total"] or 0) for r in per_traj)
    dist_tot = sum(int(r["total_distractors"] or 0) for r in per_traj)
    dist_rej = sum(int(r["rejected_distractors"] or 0) for r in per_traj)

    frag_vals = [float(r["fragmented"]) for r in per_traj if r["fragmented"] is not None]
    jit_vals = [float(r["jitter_std_px"]) for r in per_traj if r["jitter_std_px"] is not None]
    r3d_vals = [float(r["rmse_3d_m"]) for r in per_traj if r["rmse_3d_m"] is not None]
    rland_vals = [float(r["rmse_land_m"]) for r in per_traj if r["rmse_land_m"] is not None]
    lead_vals = [float(r["lead_time_s"]) for r in per_traj if r["lead_time_s"] is not None]

    return {
        "config": config_name,
        "num_trajectories": len(per_traj),
        "recall": float(tp / max(1, tp + fn)),
        "far_ball_recall": float(far_tp / max(1, far_total)),
        "precision": float(tp / max(1, tp + fp)),
        "fp_rejection_rate": float(dist_rej / max(1, dist_tot)),
        "fragmentation_rate": float(np.mean(frag_vals)) if frag_vals else 0.0,
        "high_speed_jitter_std_px": float(np.mean(jit_vals)) if jit_vals else 0.0,
        "rmse_3d_m": float(np.mean(r3d_vals)) if r3d_vals else float("nan"),
        "rmse_landing_m": float(np.mean(rland_vals)) if rland_vals else float("nan"),
        "mean_lead_time_s": float(np.mean(lead_vals)) if lead_vals else 0.0,
        "fit_success_count": len(rland_vals),
    }


def run_ablation_study(
    num_trajectories: int = 50,
    seed: int = 42,
    output_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """
    Execute E0–E4 ablation suite over `num_trajectories` deterministic scenarios,
    verify Stage 6 Gate G2-a, and optionally write JSON/Markdown reports.
    """
    t_start = time.perf_counter()
    camera, scenarios = generate_benchmark_scenarios(num_trajectories=num_trajectories, seed=seed)

    configs = ["E0", "E1", "E2", "E3", "E4"]
    per_config_traj: Dict[str, List[Dict[str, Optional[float]]]] = {c: [] for c in configs}

    for sc in scenarios:
        for cfg_idx, cfg in enumerate(configs):
            cfg_rng = np.random.default_rng(seed * 1000 + sc.traj_id * 10 + cfg_idx)
            if cfg == "E0":
                outcomes = _run_e0_or_e1(camera, sc, use_ext_a=False, rng=cfg_rng)
            elif cfg == "E1":
                outcomes = _run_e0_or_e1(camera, sc, use_ext_a=True, rng=cfg_rng)
            elif cfg == "E2":
                outcomes = _run_ekf_pipeline(camera, sc, use_ext_c=False, use_ext_d=False, rng=cfg_rng)
            elif cfg == "E3":
                outcomes = _run_ekf_pipeline(camera, sc, use_ext_c=True, use_ext_d=False, rng=cfg_rng)
            else:
                outcomes = _run_ekf_pipeline(camera, sc, use_ext_c=True, use_ext_d=True, rng=cfg_rng)

            per_config_traj[cfg].append(_eval_track_trajectory(camera, sc, outcomes, cfg))

    summary = {cfg: _aggregate_config_metrics(cfg, per_config_traj[cfg]) for cfg in configs}

    e0, e1, e2, e3, e4 = (summary[c] for c in configs)
    e1_far_gain = e1["far_ball_recall"] - e0["far_ball_recall"]
    jitter_reduction = (
        (e0["high_speed_jitter_std_px"] - e3["high_speed_jitter_std_px"]) / e0["high_speed_jitter_std_px"]
        if e0["high_speed_jitter_std_px"] > 1e-6
        else 0.0
    )

    gates = {
        "E1_far_recall_gain_ge_12pct": bool(e1_far_gain >= 0.12),
        "E2_fragmentation_lt_5pct": bool(e2["fragmentation_rate"] < 0.05 and e2["fragmentation_rate"] < e1["fragmentation_rate"]),
        "E3_jitter_std_lt_1_5px": bool(e3["high_speed_jitter_std_px"] < 1.5),
        "E3_jitter_reduction_ge_70pct": bool(jitter_reduction >= 0.70),
        "E4_fp_rejection_ge_98pct": bool(e4["fp_rejection_rate"] >= 0.98),
        "E4_fragmentation_zero": bool(e4["fragmentation_rate"] == 0.0),
        "E4_rmse_3d_le_0_08m": bool(e4["rmse_3d_m"] <= 0.08),
        "E4_rmse_landing_le_0_15m": bool(e4["rmse_landing_m"] <= 0.15),
    }
    all_passed = all(gates.values())
    elapsed_s = time.perf_counter() - t_start

    report_payload: Dict[str, object] = {
        "num_trajectories": num_trajectories,
        "seed": seed,
        "elapsed_s": round(elapsed_s, 3),
        "summary": summary,
        "derived_gains": {
            "E1_vs_E0_far_recall_gain": float(e1_far_gain),
            "E3_vs_E0_jitter_reduction": float(jitter_reduction),
        },
        "g2a_gates": gates,
        "all_gates_passed": all_passed,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        json_path = out_path / "stage6_ablation_metrics.json"
        md_path = out_path / "stage6_ablation_report.md"

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report_payload, f, indent=2, ensure_ascii=False)

        md_lines = [
            "# Stage 6 50-Trajectory Synthetic Ablation Study (E0–E4)",
            "",
            f"- Trajectories: **{num_trajectories}** (seed `{seed}`, elapsed `{elapsed_s:.2f} s`)",
            f"- Resolution: `{RESOLUTION_ORIG[0]}x{RESOLUTION_ORIG[1]}` -> TrackNet `{HEATMAP_SHAPE[1]}x{HEATMAP_SHAPE[0]}` (`{BASE_ROI_SIZE[1]}x{BASE_ROI_SIZE[0]}` adaptive ROI)",
            "",
            "## Ablation Matrix Results",
            "",
            "| Config | Recall | Far Recall | Precision | FP Reject | Frag Rate | High-Speed Jitter (px) | 3D RMSE (m) | Landing RMSE (m) | Lead Time (s) |",
            "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for cfg in configs:
            m = summary[cfg]
            md_lines.append(
                f"| **{cfg}** | {m['recall']*100:.2f}% | {m['far_ball_recall']*100:.2f}% | "
                f"{m['precision']*100:.2f}% | {m['fp_rejection_rate']*100:.2f}% | "
                f"{m['fragmentation_rate']*100:.2f}% | {m['high_speed_jitter_std_px']:.3f} | "
                f"{m['rmse_3d_m']:.4f} | {m['rmse_landing_m']:.4f} | {m['mean_lead_time_s']:.3f} |"
            )

        md_lines.extend([
            "",
            "## Gate G2-a Acceptance Verification",
            "",
            f"- E1 vs E0 Far-Ball Recall Gain: **{e1_far_gain*100:+.2f}%** (`>= 12.0%` -> {'PASS' if gates['E1_far_recall_gain_ge_12pct'] else 'FAIL'})",
            f"- E2 Occlusion Fragmentation Rate: **{e2['fragmentation_rate']*100:.2f}%** (`< 5.0%` -> {'PASS' if gates['E2_fragmentation_lt_5pct'] else 'FAIL'})",
            f"- E3 High-Speed Jitter Std: **{e3['high_speed_jitter_std_px']:.3f} px** (`< 1.5 px`, reduction **{jitter_reduction*100:.1f}%** `>= 70%` -> {'PASS' if gates['E3_jitter_std_lt_1_5px'] and gates['E3_jitter_reduction_ge_70pct'] else 'FAIL'})",
            f"- E4 False-Positive Rejection: **{e4['fp_rejection_rate']*100:.2f}%** (`>= 98.0%` -> {'PASS' if gates['E4_fp_rejection_ge_98pct'] else 'FAIL'})",
            f"- E4 Fragmentation: **{e4['fragmentation_rate']*100:.2f}%** (`== 0%` -> {'PASS' if gates['E4_fragmentation_zero'] else 'FAIL'})",
            f"- E4 3D Trajectory RMSE: **{e4['rmse_3d_m']:.4f} m** (`<= 0.08 m` -> {'PASS' if gates['E4_rmse_3d_le_0_08m'] else 'FAIL'})",
            f"- E4 Ground Landing RMSE: **{e4['rmse_landing_m']:.4f} m** (`<= 0.15 m` -> {'PASS' if gates['E4_rmse_landing_le_0_15m'] else 'FAIL'})",
            f"- Overall Gate G2-a: **{'PASS' if all_passed else 'FAIL'}**",
            "",
        ])
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md_lines))

    return report_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 6 E0-E4 50-Trajectory Ablation Study")
    parser.add_argument("--num-trajectories", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "results_summary",
    )
    args = parser.parse_args()

    res = run_ablation_study(
        num_trajectories=args.num_trajectories,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    summary = res["summary"]
    print(f"Stage 6 Ablation ({args.num_trajectories} trajectories, {res['elapsed_s']}s):")
    for cfg in ["E0", "E1", "E2", "E3", "E4"]:
        m = summary[cfg]
        print(
            f"  {cfg}: Rec={m['recall']*100:5.1f}% Far={m['far_ball_recall']*100:5.1f}% "
            f"Prec={m['precision']*100:5.1f}% FP_Rej={m['fp_rejection_rate']*100:5.1f}% "
            f"Frag={m['fragmentation_rate']*100:4.1f}% Jit={m['high_speed_jitter_std_px']:.2f}px "
            f"3D={m['rmse_3d_m']:.4f}m Land={m['rmse_landing_m']:.4f}m"
        )
    print(f"Gate G2-a all_passed={res['all_gates_passed']}: {res['g2a_gates']}")
    return 0 if res["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
