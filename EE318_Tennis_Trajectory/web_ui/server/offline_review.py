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
) -> Optional[Dict[str, Any]]:
    """Levenberg-Marquardt ballistic fit anchored softly at a known ground-bounce contact point.

    Models post-bounce free flight p(t) = p0 + v0*(t - t_anchor) + 0.5*g*(t - t_anchor)^2
    with a soft prior p0 ~ N(p_anchor, sigma_pos_m) and optional decaying velocity prior
    for very short live post-bounce windows. Never forces one parabola across impact.
    """
    ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    uv = np.asarray(pixels_uv, dtype=np.float64).reshape(-1, 2)
    if len(ts) < 2 or len(ts) != len(uv):
        return None
    if not (np.all(np.isfinite(ts)) and np.all(np.isfinite(uv))):
        return None

    tau = ts - float(t_anchor)
    if np.any(tau <= 0.0):
        return None
    span = float(tau[-1])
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
            v_init = np.array([1.0, 3.0, 0.0], dtype=np.float64)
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

        r_pix = np.empty(2 * n_obs, dtype=np.float64)
        r_pix[0::2] = camera.fx * (pts_c[:, 0] / zc) + camera.cx - uv_ideal[:, 0]
        r_pix[1::2] = camera.fy * (pts_c[:, 1] / zc) + camera.cy - uv_ideal[:, 1]
        r_p = (p0 - p_anc) * w_p
        r_v = ((v0 - v_pri_arr) * w_v) if v_pri_arr is not None else np.zeros(3, dtype=np.float64)
        r_all = np.concatenate([r_pix, r_p, r_v])

        J = np.zeros((2 * n_obs + 6, 6), dtype=np.float64)
        for i in range(n_obs):
            xi, yi, zi = pts_c[i]
            du = np.array([camera.fx / zi, 0.0, -camera.fx * xi / (zi * zi)], dtype=np.float64) @ camera.R
            dv = np.array([0.0, camera.fy / zi, -camera.fy * yi / (zi * zi)], dtype=np.float64) @ camera.R
            J[2 * i, :3] = du
            J[2 * i, 3:] = tau[i] * du
            J[2 * i + 1, :3] = dv
            J[2 * i + 1, 3:] = tau[i] * dv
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
    if disc > 0.0:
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
                expected = _predict_local_continuity(r["capture_s"], anchor_pool, r["capture_s"])
                if expected is not None:
                    res_m = _dist_2d(r["mono_uv"], expected)
                    res_t = _dist_2d(r["tracknet_uv"], expected)
                    if res_m <= 35.0 and res_t > 60.0:
                        accepted_uv = [float(r["mono_uv"][0]), float(r["mono_uv"][1])]
                        accepted_source = "MONO_CONTINUITY"
                        decision_rule = "MONO_CONTINUITY"
                        decision_reason = (
                            f"偏差 {dist_px:.2f} px；局部连续性预测残差 Mono={res_m:.1f} px ≤ 35 px，"
                            f"TrackNet={res_t:.1f} px > 60 px，采纳 Mono"
                        )
                    elif res_t <= 35.0 and res_m > 60.0:
                        accepted_uv = [float(r["tracknet_uv"][0]), float(r["tracknet_uv"][1])]
                        accepted_source = "TRACKNET_CONTINUITY"
                        decision_rule = "TRACKNET_CONTINUITY"
                        decision_reason = (
                            f"偏差 {dist_px:.2f} px；局部连续性预测残差 TrackNet={res_t:.1f} px ≤ 35 px，"
                            f"Mono={res_m:.1f} px > 60 px，采纳 TrackNet"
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


def segment_accepted_observations(
    obs_list: List[Tuple[int, float, float, float]],
    max_time_gap_s: float = 0.12,
    cusp_slope_px_per_s: float = 150.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split accepted (frame, capture_s, u, v) observations across time gaps, jumps, and ground bounces.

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

    # Step B: split across ground-bounce cusps in v(t) (local maximum of v, falling then rising)
    segments: List[Dict[str, Any]] = []
    bounce_frames: List[Dict[str, Any]] = []
    seg_id = 0

    for start_reason, chunk in raw_chunks:
        n = len(chunk)
        cusp_indices: List[int] = []
        if n >= 7:
            for k in range(3, n - 3):
                vk = chunk[k][3]
                local_vs = [chunk[j][3] for j in range(k - 2, k + 3)]
                if vk < max(local_vs) - 1e-6:
                    continue
                dt_before = chunk[k][1] - chunk[k - 3][1]
                dt_after = chunk[k + 3][1] - chunk[k][1]
                if dt_before <= 1e-6 or dt_after <= 1e-6:
                    continue
                slope_before = (vk - chunk[k - 3][3]) / dt_before
                slope_after = (chunk[k + 3][3] - vk) / dt_after
                if slope_before > cusp_slope_px_per_s and slope_after < -cusp_slope_px_per_s:
                    # Keep only the sharpest peak when adjacent points tie
                    if not cusp_indices or k - cusp_indices[-1] > 4:
                        cusp_indices.append(k)
                    elif vk > chunk[cusp_indices[-1]][3]:
                        cusp_indices[-1] = k

        if not cusp_indices:
            seg_id += 1
            segments.append({
                "segment_id": f"seg_{seg_id}",
                "split_in_reason": start_reason,
                "observations": chunk,
            })
            continue

        slice_start = 0
        reason = start_reason
        prev_bounce_info = None
        for k in cusp_indices:
            pre = chunk[slice_start:k]
            if pre:
                seg_id += 1
                segments.append({
                    "segment_id": f"seg_{seg_id}",
                    "split_in_reason": reason,
                    "bounce_frame_info": prev_bounce_info,
                    "observations": pre,
                })
            binfo = {
                "frame": chunk[k][0],
                "capture_s": chunk[k][1],
                "uv": [float(chunk[k][2]), float(chunk[k][3])],
                "reason": "GROUND_BOUNCE_CUSP",
            }
            bounce_frames.append(binfo)
            prev_bounce_info = binfo
            slice_start = k + 1
            reason = "GROUND_BOUNCE_CUSP"

        tail = chunk[slice_start:]
        if tail:
            seg_id += 1
            segments.append({
                "segment_id": f"seg_{seg_id}",
                "split_in_reason": reason,
                "bounce_frame_info": prev_bounce_info,
                "observations": tail,
            })

    return segments, bounce_frames


def run_offline_3d_reconstruction(
    clip_dir: Path,
    repo_root: Path,
    review_doc: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Reconstruct hindsight gravity-constrained 3D ball positions from accepted 2D observations.

    Supports continuous multi-bounce tracking:
    - Splits across time gaps, spatial jumps, and ground-bounce cusps (never forces one parabola across impact).
    - Computes a physically grounded 3D contact point at each bounce frame (ball radius height Y = 0.0335 m).
    - Anchors post-bounce segments softly to the bounce contact point so 3D positions remain continuous across bounces.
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
    accepted_obs: List[Tuple[int, float, float, float]] = []
    for r in review_frames:
        if r.get("comparison") == "MISSING_FRAME" or r.get("capture_s") is None:
            continue
        uv = r.get("accepted_uv")
        if uv is not None and len(uv) == 2:
            accepted_obs.append((int(r["frame"]), float(r["capture_s"]), float(uv[0]), float(uv[1])))

    segments_raw, bounce_frames = segment_accepted_observations(accepted_obs)
    bounce_by_frame = {int(b["frame"]): b for b in bounce_frames}
    fitter = GravityTrajectoryFitter(ground_y=BALL_RADIUS_M)

    # Map each recorded frame to its reconstructed 3D result (None when insufficient/failed)
    frame_3d_map: Dict[int, Dict[str, Any]] = {}
    segment_summaries: List[Dict[str, Any]] = []
    hindsight_points: List[Dict[str, Any]] = []

    prev_seg_landing: Optional[np.ndarray] = None
    prev_seg_id: Optional[str] = None

    for seg in segments_raw:
        seg_id = seg["segment_id"]
        obs = seg["observations"]
        seg_frames = [o[0] for o in obs]
        seg_times = [o[1] for o in obs]
        seg_uv = [(o[2], o[3]) for o in obs]

        # If this segment immediately follows a detected ground bounce, compute the 3D bounce contact point first.
        bounce_anchor_pt: Optional[np.ndarray] = None
        bounce_anchor_t: Optional[float] = None
        binfo = seg.get("bounce_frame_info")
        if seg["split_in_reason"] == "GROUND_BOUNCE_CUSP" and binfo is not None:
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

        if bounce_anchor_pt is not None and bounce_anchor_t is not None and len(obs) >= 3:
            anchored = fit_bounce_anchored_ballistic(
                seg_times,
                seg_uv,
                camera,
                t_anchor=bounce_anchor_t,
                p_anchor=bounce_anchor_pt,
                v_prior=None,
                ground_y=BALL_RADIUS_M,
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

        seg_summary = {
            "segment_id": seg_id,
            "split_in_reason": seg["split_in_reason"],
            "bounce_anchored": bool(bounce_anchor_pt is not None),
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
            for rf in review_frames:
                fnum = int(rf["frame"])
                if not (seg_frames[0] <= fnum <= seg_frames[-1]):
                    continue
                if rf.get("comparison") == "MISSING_FRAME" or rf.get("capture_s") is None:
                    continue
                t_val = float(rf["capture_s"])
                if land_time is not None and t_val > land_time + 0.02:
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
                    "status": "OK",
                    "reason": reason,
                    "segment_id": seg_id,
                    "reproj_rmse_px": seg_summary["reproj_rmse_px"],
                    "landing_xz_m": seg_summary["landing_xz_m"],
                    "landing_time_s": seg_summary["landing_time_s"],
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
