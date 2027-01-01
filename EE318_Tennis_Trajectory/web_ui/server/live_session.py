"""Single-owner frame session for the local Web console.

Supports two frame sources sharing the exact same downstream pipeline:
- Real camera (`CameraFrameSource`, opened once per session)
- Explicit Group 23 test input (`Trial23FrameSource`, reads archived raw frames + timestamps)

Real-time capture runs only MonoBallTracker on the critical path. Gravity-constrained
landing prediction runs in a decoupled single-slot keep-latest PredictionWorker thread.
Unmarked images, capture timestamps, live Mono results, and the calibration snapshot are
sealed before any offline TrackNet review or hindsight 3D reconstruction reads them.
"""
from __future__ import annotations

import csv
import json
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

if __package__:
    from .offline_review import (
        ACTIVE_STATES,
        BALL_RADIUS_M,
        ReviewJobManager,
        ReviewState,
        STATE_LABELS,
        fit_bounce_anchored_ballistic,
        mark_manifest_unreviewed_or_failed,
        read_json,
        utc_now_iso,
        validate_calibration_snapshot,
        write_json_atomic,
    )
else:
    from offline_review import (
        ACTIVE_STATES,
        BALL_RADIUS_M,
        ReviewJobManager,
        ReviewState,
        STATE_LABELS,
        fit_bounce_anchored_ballistic,
        mark_manifest_unreviewed_or_failed,
        read_json,
        utc_now_iso,
        validate_calibration_snapshot,
        write_json_atomic,
    )


DEFAULT_PREDICTION_STALE_S = 0.35


@dataclass(frozen=True)
class PredictionTask:
    basis_frame: int
    basis_captured_ns: int
    origin_ns: int
    times_s: Tuple[float, ...]
    pixels_uv: Tuple[Tuple[float, float], ...]
    observation_count: int
    track_state: str
    clear_only: bool = False
    reason: Optional[str] = None
    bounce_anchor: Optional[Tuple[float, Tuple[float, float, float], Optional[Tuple[float, float, float]]]] = None
    bounce_index: int = 0
    generation: int = 0


class PredictionWorker:
    """Decoupled background worker with a single-slot keep-latest pending task.

    Supports continuous multi-bounce 3D tracking:
    - Tighter uncertainty gating on unanchored early arcs suppresses depth/landing spikes.
    - After a causally detected ground bounce, uses bounce-anchored ballistic LM until
      the free post-bounce arc has sufficient time span to converge independently.
    """

    def __init__(self, camera_model, fitter=None, stale_after_s: float = DEFAULT_PREDICTION_STALE_S):
        self.camera_model = camera_model
        if fitter is None:
            from src.trajectory_fitter import GravityTrajectoryFitter
            fitter = GravityTrajectoryFitter(
                min_time_span_s=0.12,
                max_landing_std_m=0.50,
                ground_y=BALL_RADIUS_M,
            )
        self.fitter = fitter
        self.stale_after_s = float(stale_after_s)

        self._cond = threading.Condition()
        self._pending: Optional[PredictionTask] = None
        self._latest: Optional[Dict[str, Any]] = None
        self._closed = False
        self._generation = 0

        self.tasks_submitted = 0
        self.tasks_completed = 0
        self.tasks_replaced = 0
        self._thread = threading.Thread(target=self._run, name="ee318-prediction", daemon=True)
        self._thread.start()

    def reset(self) -> None:
        with self._cond:
            self._generation += 1
            self._pending = None
            self._latest = None

    def submit(self, task: PredictionTask) -> None:
        with self._cond:
            if self._closed:
                return
            stamped = PredictionTask(
                basis_frame=task.basis_frame,
                basis_captured_ns=task.basis_captured_ns,
                origin_ns=task.origin_ns,
                times_s=task.times_s,
                pixels_uv=task.pixels_uv,
                observation_count=task.observation_count,
                track_state=task.track_state,
                clear_only=task.clear_only,
                reason=task.reason,
                bounce_anchor=task.bounce_anchor,
                bounce_index=task.bounce_index,
                generation=self._generation,
            )
            if self._pending is not None:
                self.tasks_replaced += 1
            self._pending = stamped
            self.tasks_submitted += 1
            self._cond.notify()

    def get_latest(self, current_captured_ns: int) -> Dict[str, Any]:
        with self._cond:
            if self._latest is None:
                return {
                    "status": "IDLE",
                    "reason": "等待有效观测",
                    "basis_frame": None,
                    "basis_captured_ns": None,
                    "available_ns": None,
                    "compute_ms": None,
                    "observation_count": 0,
                    "stale": False,
                    "landing_xz_m": None,
                    "remaining_ms": None,
                    "ball_3d": None,
                    "x_land": None,
                    "z_land": None,
                }
            res = dict(self._latest)

        basis_ns = res.get("basis_captured_ns")
        if res.get("status") == "SUCCESS" and basis_ns is not None:
            age_s = (current_captured_ns - basis_ns) * 1e-9
            if age_s > self.stale_after_s:
                res["status"] = "STALE"
                res["stale"] = True
                res["reason"] = f"预测已过期（依据帧 F{res['basis_frame']} 距今 {age_s * 1000:.0f} ms）"
                res["landing_xz_m"] = None
                res["x_land"] = None
                res["z_land"] = None
                res["remaining_ms"] = None
                res["ball_3d"] = None
        return res

    def close(self, timeout: float = 2.0) -> None:
        with self._cond:
            self._closed = True
            self._pending = None
            self._cond.notify()
        self._thread.join(timeout=timeout)

    def _compute(self, task: PredictionTask) -> Dict[str, Any]:
        t0 = time.monotonic_ns()
        base = {
            "basis_frame": task.basis_frame,
            "basis_captured_ns": task.basis_captured_ns,
            "observation_count": task.observation_count,
            "bounce_index": task.bounce_index,
            "stale": False,
            "landing_xz_m": None,
            "x_land": None,
            "z_land": None,
            "remaining_ms": None,
            "ball_3d": None,
            "landing_velocity_mps": None,
        }
        if task.clear_only:
            avail = time.monotonic_ns()
            return {
                **base,
                "status": "NO_LOCKED_OBSERVATION",
                "reason": task.reason or f"当前无有效锁定观测 ({task.track_state})",
                "available_ns": avail,
                "compute_ms": round((avail - t0) * 1e-6, 3),
            }

        # Bounce-anchored post-bounce continuous 3D tracking (active immediately after bounce).
        if task.bounce_anchor is not None and len(task.times_s) >= 2:
            t_anc, p_anc, v_pri = task.bounce_anchor
            span_s = task.times_s[-1] - task.times_s[0]
            use_free_gravity = len(task.times_s) >= self.fitter.min_observations and span_s >= 0.28
            if use_free_gravity:
                try:
                    fit = self.fitter.fit_from_pixels(task.times_s, task.pixels_uv, self.camera_model)
                except Exception:
                    fit = None
                if fit is not None and fit.success:
                    avail = time.monotonic_ns()
                    t_basis = task.times_s[-1]
                    pos = fit.position_at(t_basis)
                    remaining_ms = float((fit.landing_time - t_basis) * 1000.0)
                    ball_3d = (
                        {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])}
                        if pos is not None and np.all(np.isfinite(pos))
                        else None
                    )
                    lvel = (
                        [float(fit.landing_velocity[0]), float(fit.landing_velocity[1]), float(fit.landing_velocity[2])]
                        if fit.landing_velocity is not None
                        else None
                    )
                    if remaining_ms > 0.0:
                        x_land = float(fit.landing_point[0])
                        z_land = float(fit.landing_point[2])
                        return {
                            **base,
                            "status": "SUCCESS",
                            "reason": None,
                            "available_ns": avail,
                            "compute_ms": round((avail - t0) * 1e-6, 3),
                            "landing_xz_m": [x_land, z_land],
                            "x_land": x_land,
                            "z_land": z_land,
                            "remaining_ms": round(remaining_ms, 2),
                            "ball_3d": ball_3d,
                            "landing_velocity_mps": lvel,
                        }

            anchored = fit_bounce_anchored_ballistic(
                task.times_s,
                task.pixels_uv,
                self.camera_model,
                t_anchor=t_anc,
                p_anchor=p_anc,
                v_prior=v_pri,
                ground_y=BALL_RADIUS_M,
            )
            avail = time.monotonic_ns()
            compute_ms = round((avail - t0) * 1e-6, 3)
            if anchored is not None and anchored["success"]:
                t_basis = task.times_s[-1]
                pos = anchored["position_at"](t_basis)
                ball_3d = (
                    {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])}
                    if pos is not None and np.all(np.isfinite(pos))
                    else None
                )
                lvel = (
                    [float(anchored["landing_velocity"][0]), float(anchored["landing_velocity"][1]), float(anchored["landing_velocity"][2])]
                    if anchored.get("landing_velocity") is not None
                    else None
                )
                rem_ms = (
                    float((anchored["landing_time"] - t_basis) * 1000.0)
                    if anchored.get("landing_time") is not None
                    else None
                )
                if rem_ms is not None and rem_ms > 0.0 and anchored.get("landing_point") is not None:
                    x_land = float(anchored["landing_point"][0])
                    z_land = float(anchored["landing_point"][2])
                    return {
                        **base,
                        "status": "SUCCESS",
                        "reason": f"反弹段触地锚定追踪 (第 {task.bounce_index} 次弹跳后)",
                        "available_ns": avail,
                        "compute_ms": compute_ms,
                        "landing_xz_m": [x_land, z_land],
                        "x_land": x_land,
                        "z_land": z_land,
                        "remaining_ms": round(rem_ms, 2),
                        "ball_3d": ball_3d,
                        "landing_velocity_mps": lvel,
                    }
                return {
                    **base,
                    "status": "PAST",
                    "reason": "反弹段预测触地时刻已过",
                    "available_ns": avail,
                    "compute_ms": compute_ms,
                    "ball_3d": ball_3d,
                    "landing_velocity_mps": lvel,
                }

        if len(task.times_s) < self.fitter.min_observations:
            avail = time.monotonic_ns()
            return {
                **base,
                "status": "INSUFFICIENT_OBSERVATIONS",
                "reason": f"观测点不足 ({len(task.times_s)}/{self.fitter.min_observations})",
                "available_ns": avail,
                "compute_ms": round((avail - t0) * 1e-6, 3),
            }
        if task.times_s[-1] - task.times_s[0] < self.fitter.min_time_span_s:
            avail = time.monotonic_ns()
            return {
                **base,
                "status": "INSUFFICIENT_TIME_SPAN",
                "reason": f"观测跨度不足 ({(task.times_s[-1] - task.times_s[0]) * 1000:.1f} ms)",
                "available_ns": avail,
                "compute_ms": round((avail - t0) * 1e-6, 3),
            }
        try:
            fit = self.fitter.fit_from_pixels(task.times_s, task.pixels_uv, self.camera_model)
        except Exception as exc:
            avail = time.monotonic_ns()
            return {
                **base,
                "status": "FIT_FAILED",
                "reason": f"拟合异常: {exc}",
                "available_ns": avail,
                "compute_ms": round((avail - t0) * 1e-6, 3),
            }
        avail = time.monotonic_ns()
        compute_ms = round((avail - t0) * 1e-6, 3)
        if not fit.success:
            return {
                **base,
                "status": fit.status,
                "reason": fit.failure_reason or fit.status,
                "available_ns": avail,
                "compute_ms": compute_ms,
            }
        t_basis = task.times_s[-1]
        pos = fit.position_at(t_basis)
        remaining_ms = float((fit.landing_time - t_basis) * 1000.0)
        ball_3d = (
            {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])}
            if pos is not None and np.all(np.isfinite(pos))
            else None
        )
        lvel = (
            [float(fit.landing_velocity[0]), float(fit.landing_velocity[1]), float(fit.landing_velocity[2])]
            if getattr(fit, "landing_velocity", None) is not None
            else None
        )
        if remaining_ms <= 0.0:
            return {
                **base,
                "status": "PAST",
                "reason": "预测触地时刻已过",
                "available_ns": avail,
                "compute_ms": compute_ms,
                "ball_3d": ball_3d,
                "landing_velocity_mps": lvel,
            }
        x_land = float(fit.landing_point[0])
        z_land = float(fit.landing_point[2])
        return {
            **base,
            "status": "SUCCESS",
            "reason": None,
            "available_ns": avail,
            "compute_ms": compute_ms,
            "landing_xz_m": [x_land, z_land],
            "x_land": x_land,
            "z_land": z_land,
            "remaining_ms": round(remaining_ms, 2),
            "ball_3d": ball_3d,
            "landing_velocity_mps": lvel,
        }

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._pending is not None or self._closed)
                if self._pending is None:
                    return
                task, self._pending = self._pending, None
            result = self._compute(task)
            with self._cond:
                if task.generation == self._generation:
                    self._latest = result
                self.tasks_completed += 1


ARCHIVE_TRIALS: Dict[str, Dict[str, Any]] = {
    "trial22": {
        "dir_name": "22_试抛02",
        "title": "第 22 组测试输入",
        "default_range": [160, 305],
        "replay_subdir": None,
    },
    "trial23": {
        "dir_name": "23_试抛03",
        "title": "第 23 组测试输入",
        "default_range": [160, 305],
        "replay_subdir": "trial23",
    },
}


def discover_trial_source(repo_root: Path, trial_id: str = "trial23") -> Dict[str, Any]:
    """Locate the highest-fidelity available archived trial source on disk."""
    spec = ARCHIVE_TRIALS.get(trial_id)
    if spec is None:
        raise ValueError(f"Unsupported archive trial: {trial_id}")
    dir_name = spec["dir_name"]
    title = spec["title"]
    default_range = list(spec["default_range"])
    trial_dir = repo_root / "现场记录" / "采集记录" / dir_name
    npy_path = trial_dir / "灰度原帧.npy"
    ts_path = trial_dir / "时间戳.csv"
    calib_path = trial_dir / "camera_calib.json"
    layout_path = trial_dir / "field_layout.json"
    mp4_path = repo_root / "现场记录" / "视频" / dir_name / "试抛.mp4"
    replay_manifest = (
        repo_root / "EE318_Tennis_Trajectory" / "web_ui" / "replay_data" / spec["replay_subdir"] / "manifest.json"
        if spec.get("replay_subdir")
        else None
    )

    if npy_path.is_file() and ts_path.is_file() and calib_path.is_file():
        return {
            "available": True,
            "trial_id": trial_id,
            "kind": "raw_npy_archive",
            "label": f"{title}（无损灰度原帧 .npy）",
            "compression": "lossless_uint8_gray_npy",
            "trial_dir": str(trial_dir),
            "media_path": str(npy_path),
            "timestamp_csv": str(ts_path),
            "calibration_path": str(calib_path),
            "layout_path": str(layout_path) if layout_path.is_file() else None,
            "default_range": default_range,
        }
    if mp4_path.is_file() and ts_path.is_file() and calib_path.is_file():
        return {
            "available": True,
            "trial_id": trial_id,
            "kind": "archive_mp4",
            "label": f"{title}（归档原片 MP4）",
            "compression": "h264_mp4",
            "trial_dir": str(trial_dir),
            "media_path": str(mp4_path),
            "timestamp_csv": str(ts_path),
            "calibration_path": str(calib_path),
            "layout_path": str(layout_path) if layout_path.is_file() else None,
            "default_range": default_range,
        }
    if replay_manifest is not None and replay_manifest.is_file():
        return {
            "available": True,
            "trial_id": trial_id,
            "kind": "jpeg_replay_bundle",
            "label": f"{title}（JPEG 回放包）",
            "compression": "jpeg_q88",
            "trial_dir": str(replay_manifest.parent),
            "media_path": str(replay_manifest),
            "timestamp_csv": None,
            "calibration_path": str(calib_path) if calib_path.is_file() else None,
            "layout_path": str(layout_path) if layout_path.is_file() else None,
            "default_range": [179, 305],
        }
    return {
        "available": False,
        "trial_id": trial_id,
        "kind": None,
        "label": f"{title}（本机未找到素材）",
        "compression": None,
        "trial_dir": None,
        "media_path": None,
        "default_range": None,
    }


def discover_trial23_source(repo_root: Path) -> Dict[str, Any]:
    """Locate the highest-fidelity available Group 23 archive source on disk."""
    return discover_trial_source(repo_root, trial_id="trial23")


class Trial23FrameSource:
    """Replaces ONLY the camera frame source with archived trial frames and real capture cadence."""

    def __init__(
        self,
        repo_root: Path,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
        realtime_pace: float = 1.0,
        trial_id: str = "trial23",
    ):
        info = discover_trial_source(repo_root, trial_id=trial_id)
        if not info["available"]:
            raise RuntimeError(f"未在本机找到 {trial_id} 归档原片或回放包素材")
        self.trial_id = trial_id
        self.info = info
        self.kind = info["kind"]
        self.compression = info["compression"]
        self.source_mode = f"{trial_id}_test_input"
        self.source_label = info["label"]
        self.realtime_pace = max(0.0, float(realtime_pace))
        self.repo_root = Path(repo_root)
        self.eof_reached = False
        self._raw = None
        self._mp4_cap = None
        self._mp4_pos = 0
        self._manifest = None
        self._times_ns: Dict[int, int] = {}
        self._clock_base_ns = time.monotonic_ns()
        self._prev_emit_ns: Optional[int] = None

        if self.kind in ("raw_npy_archive", "archive_mp4"):
            with Path(info["timestamp_csv"]).open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    self._times_ns[int(row["frame"])] = int(row["monotonic_ns"])
            all_frames = sorted(self._times_ns)
            default_start, default_end = info["default_range"]
            self.start_frame = max(all_frames[0], int(start_frame if start_frame is not None else default_start))
            self.end_frame = min(all_frames[-1], int(end_frame if end_frame is not None else default_end))
            if self.start_frame >= self.end_frame:
                raise ValueError(f"Invalid Group 23 frame range: [{self.start_frame}, {self.end_frame}]")
            if self.kind == "raw_npy_archive":
                self._raw = np.load(info["media_path"], mmap_mode="r")
                self.height, self.width = int(self._raw.shape[1]), int(self._raw.shape[2])
            else:
                self._mp4_cap = cv2.VideoCapture(info["media_path"])
                if not self._mp4_cap.isOpened():
                    raise RuntimeError(f"Cannot open Group 23 video: {info['media_path']}")
                self.width = int(self._mp4_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                self.height = int(self._mp4_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self._origin_src_ns = self._times_ns[self.start_frame]
        else:
            manifest = read_json(Path(info["media_path"]))
            self._manifest = manifest
            self.width, self.height = map(int, manifest["frame_size"])
            self._manifest_rows = {int(r["frame"]): r for r in manifest["frames"]}
            all_frames = sorted(self._manifest_rows)
            self.start_frame = max(all_frames[0], int(start_frame if start_frame is not None else all_frames[0]))
            self.end_frame = min(all_frames[-1], int(end_frame if end_frame is not None else all_frames[-1]))
            self._origin_src_ns = int(round(self._manifest_rows[self.start_frame]["capture_s"] * 1e9))

        self.cursor = self.start_frame
        self._last_src_ns: Optional[int] = None

    def load_calibration(self, fallback_config_dir: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        calib_path = Path(self.info["calibration_path"]) if self.info.get("calibration_path") else (fallback_config_dir / "camera_calib.json")
        layout_path = Path(self.info["layout_path"]) if self.info.get("layout_path") else (fallback_config_dir / "field_layout.json")
        calibration = read_json(calib_path)
        layout = read_json(layout_path) if layout_path.is_file() else {"markers": []}
        return calibration, layout

    def source_metadata(self) -> Dict[str, Any]:
        return {
            "source_mode": self.source_mode,
            "source_label": self.source_label,
            "input_source_kind": self.kind,
            "compression": self.compression,
            "input_frame_range": [self.start_frame, self.end_frame],
            "realtime_pace": self.realtime_pace,
        }

    def _read_image(self, frame_num: int) -> np.ndarray:
        if self.kind == "raw_npy_archive":
            gray = np.asarray(self._raw[frame_num], dtype=np.uint8)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        if self.kind == "archive_mp4":
            if frame_num < self._mp4_pos:
                self._mp4_cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                self._mp4_pos = frame_num
            while self._mp4_pos < frame_num:
                if not self._mp4_cap.grab():
                    raise RuntimeError(f"Failed seeking Group 23 MP4 to frame {frame_num}")
                self._mp4_pos += 1
            ok, img = self._mp4_cap.read()
            self._mp4_pos += 1
            if not ok or img is None:
                raise RuntimeError(f"Failed reading Group 23 MP4 frame {frame_num}")
            return img
        img_path = Path(self.info["trial_dir"]) / "frames" / f"{frame_num}.jpg"
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"Failed reading Group 23 JPEG frame {img_path}")
        return img

    def _src_timestamp_ns(self, frame_num: int) -> int:
        if self.kind in ("raw_npy_archive", "archive_mp4"):
            return self._times_ns[frame_num]
        return int(round(self._manifest_rows[frame_num]["capture_s"] * 1e9))

    def read_next(self, is_recording: bool, stop_event: threading.Event) -> Optional[Tuple[int, int, np.ndarray, bool]]:
        """Return (orig_frame_num, monotonic_ns, frame_bgr, reset_pass) or None if stopped / holding at EOF."""
        reset_pass = False
        if self.cursor > self.end_frame:
            if is_recording:
                self.eof_reached = True
                time.sleep(0.05)
                return None
            # Loop cleanly in preview mode so users can watch and press Record whenever ready.
            if self.realtime_pace > 0.0:
                end_wait = time.monotonic() + 0.4
                while time.monotonic() < end_wait and not stop_event.is_set():
                    time.sleep(0.02)
            if stop_event.is_set():
                return None
            self.cursor = self.start_frame
            self._last_src_ns = None
            self.eof_reached = False
            reset_pass = True

        frame_num = self.cursor
        src_ns = self._src_timestamp_ns(frame_num)
        if self._last_src_ns is not None and self.realtime_pace > 0.0:
            dt_s = max(0.0, (src_ns - self._last_src_ns) * 1e-9) * self.realtime_pace
            if dt_s > 0.0:
                stop_event.wait(timeout=min(dt_s, 0.25))
                if stop_event.is_set():
                    return None

        img = self._read_image(frame_num)
        # Preserve original inter-frame monotonic intervals while remaining strictly increasing across loops.
        if self._last_src_ns is None or self._prev_emit_ns is None:
            now_ns = time.monotonic_ns()
            captured_ns = now_ns if self._prev_emit_ns is None else max(now_ns, self._prev_emit_ns + 1_000_000)
        else:
            dt_ns = max(1, src_ns - self._last_src_ns)
            captured_ns = self._prev_emit_ns + dt_ns
        self._last_src_ns = src_ns
        self._prev_emit_ns = captured_ns
        self.cursor += 1
        return frame_num, captured_ns, img, reset_pass

    def close(self) -> None:
        if self._mp4_cap is not None:
            self._mp4_cap.release()
            self._mp4_cap = None


class LiveSession:
    def __init__(
        self,
        output_root: Path,
        config_dir: Path,
        device: int = 0,
        frame_size=(1280, 720),
        fps=120,
        publish: Optional[Callable] = None,
        review_manager: Optional[ReviewJobManager] = None,
        repo_root: Optional[Path] = None,
    ):
        self.output_root = Path(output_root)
        self.config_dir = Path(config_dir)
        self.repo_root = Path(repo_root) if repo_root is not None else self.config_dir.parent.parent
        self.device = int(device)
        self.width, self.height = map(int, frame_size)
        self.fps = int(fps)
        self.publish = publish or (lambda _item: None)
        self.review_manager = review_manager

        self.lock = threading.RLock()
        self.control_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.capture = None
        self.trial_source: Optional[Trial23FrameSource] = None
        self.prediction_worker: Optional[PredictionWorker] = None

        self.source_mode = "camera"
        self.source_meta: Dict[str, Any] = {
            "source_mode": "camera",
            "source_label": "真实相机",
            "input_source_kind": "camera_device",
            "compression": "uncompressed_capture",
            "input_frame_range": None,
        }
        self._start_opts: Dict[str, Any] = {}

        self.session_id = None
        self.session_dir: Optional[Path] = None
        self.active_clip_id: Optional[str] = None
        self.last_clip_id: Optional[str] = None
        self.last_replay_url: Optional[str] = None

        self.writer = None
        self.csv_file = None
        self.csv_writer = None
        self.ts_file = None
        self.ts_writer = None

        self.latest_jpeg = None
        self.recent_frames = deque(maxlen=max(1, 2 * self.fps))
        self.latest = None
        self.error = None
        self.recording = False
        self.frame_index = 0
        self.recorded_frames: List[Dict[str, Any]] = []
        self.recorded_mono_rows: List[Dict[str, Any]] = []
        self.marker_layout: List[Dict[str, Any]] = []
        self.calibration_snapshot: Optional[Dict[str, Any]] = None
        self.layout_snapshot: Optional[Dict[str, Any]] = None
        self.pnp_status: Optional[Dict[str, Any]] = None
        self._pending_camera_model: Optional[CameraModel] = None

        # Separate operational counters
        self.preview_skipped_frames = 0
        self.recording_dropped_frames = 0
        self._last_recorded_frame_num: Optional[int] = None

    def _running(self):
        return bool(self.thread and self.thread.is_alive() and not self.stop_event.is_set() and not self.error)

    def _counters(self) -> Dict[str, int]:
        replaced = self.prediction_worker.tasks_replaced if self.prediction_worker is not None else 0
        return {
            "preview_skipped_frames": int(self.preview_skipped_frames),
            "prediction_tasks_replaced": int(replaced),
            "recording_dropped_frames": int(self.recording_dropped_frames),
        }

    def status(self):
        with self.lock:
            clip_state = None
            cid = self.active_clip_id or self.last_clip_id
            if cid and self.review_manager is not None:
                try:
                    clip_state = self.review_manager.get_clip(cid)
                except KeyError:
                    clip_state = None
            return {
                "running": self._running(),
                "recording": self.recording,
                "session_id": self.session_id,
                "clip_id": cid,
                "source_mode": self.source_mode,
                "source_meta": dict(self.source_meta),
                "frames": self.frame_index,
                "error": self.error,
                "replay_url": self._replay_url(),
                "counters": self._counters(),
                "review": clip_state,
                "pnp_status": dict(self.pnp_status) if self.pnp_status else None,
                "latest": dict(self.latest) if self.latest else None,
            }

    def start(
        self,
        source: str = "camera",
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
        realtime_pace: float = 1.0,
    ):
        with self.control_lock:
            return self._start(
                source=source,
                start_frame=start_frame,
                end_frame=end_frame,
                realtime_pace=realtime_pace,
            )

    def _start(
        self,
        source: str = "camera",
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
        realtime_pace: float = 1.0,
    ):
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                if self.stop_event.is_set():
                    raise RuntimeError("Camera worker is still stopping")
                return self.status()
            if source not in ("camera", *ARCHIVE_TRIALS.keys()):
                raise ValueError(f"Unsupported live input source: {source}")
            self.source_mode = source
            self._start_opts = {
                "start_frame": start_frame,
                "end_frame": end_frame,
                "realtime_pace": realtime_pace,
            }
            self.error = None
            self.stop_event.clear()
            self.frame_index = 0
            self.latest = None
            self.latest_jpeg = None
            self.recent_frames.clear()
            self.preview_skipped_frames = 0
            self.recording_dropped_frames = 0
            self._last_recorded_frame_num = None
            prefix = source if source in ARCHIVE_TRIALS else "camera"
            self.session_id = datetime.now().strftime(f"{prefix}_%Y%m%d_%H%M%S_%f")
            self.session_dir = None
            self.active_clip_id = None
            self.thread = threading.Thread(target=self._run, name=f"ee318-{prefix}", daemon=True)
            self.thread.start()

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            state = self.status()
            if state["running"] and state["frames"] > 0:
                return state
            if state["error"]:
                raise RuntimeError(state["error"])
            time.sleep(0.02)
        state = self.status()
        self.stop_event.set()
        raise RuntimeError(state["error"] or "Camera did not produce a frame within 3 seconds")

    def stop(self):
        with self.control_lock:
            self.stop_event.set()
            thread = self.thread
            if thread is not None:
                thread.join(timeout=5.0)
                if thread.is_alive():
                    raise RuntimeError("Camera worker did not stop within 5 seconds")
            return self.status()

    def preview(self, session_id, after):
        """Read a JPEG and its analysis together, or no update after `after`."""
        with self.lock:
            if not self._running() or (session_id and session_id != self.session_id):
                raise RuntimeError(self.error or "Start a real camera session first")
            if self.latest is None or self.latest["frame"] <= after:
                return None
            if after >= 0 and self.latest["frame"] > after + 1:
                self.preview_skipped_frames += int(self.latest["frame"] - after - 1)
            return self.latest_jpeg, dict(self.latest)

    def _run(self):
        try:
            project_root = self.config_dir.parent
            if str(project_root) not in sys.path:
                sys.path.insert(0, str(project_root))
            from src.camera_geometry import CameraModel, ray_ground_intersection
            from src.mono_tracker import MonoBallTracker

            if self.source_mode in ARCHIVE_TRIALS:
                ts = Trial23FrameSource(
                    self.repo_root,
                    start_frame=self._start_opts.get("start_frame"),
                    end_frame=self._start_opts.get("end_frame"),
                    realtime_pace=self._start_opts.get("realtime_pace", 1.0),
                    trial_id=self.source_mode,
                )
                self.trial_source = ts
                self.width, self.height = ts.width, ts.height
                calibration, layout = ts.load_calibration(self.config_dir)
                self.source_meta = ts.source_metadata()
                first_pkt = ts.read_next(is_recording=False, stop_event=self.stop_event)
                if first_pkt is None:
                    raise RuntimeError(f"{self.source_mode} test input returned no frame")
                frame_num, captured_ns, probe, _ = first_pkt
            else:
                cap = cv2.VideoCapture(self.device, cv2.CAP_AVFOUNDATION if hasattr(cv2, "CAP_AVFOUNDATION") else 0)
                self.capture = cap
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                cap.set(cv2.CAP_PROP_FPS, self.fps)
                if not cap.isOpened():
                    raise RuntimeError(
                        f"Cannot open camera device {self.device}; check connection and OS camera permission"
                    )
                ok, probe = cap.read()
                captured_ns = time.monotonic_ns()
                if not ok or probe is None:
                    raise RuntimeError("Camera opened but did not return a frame")
                if probe.shape[1] != self.width or probe.shape[0] != self.height:
                    raise RuntimeError(f"Expected {self.width}x{self.height}, got {probe.shape[1]}x{probe.shape[0]}")
                frame_num = 0
                calibration = read_json(self.config_dir / "camera_calib.json")
                layout = read_json(self.config_dir / "field_layout.json") if (self.config_dir / "field_layout.json").is_file() else {"markers": []}
                self.source_meta = {
                    "source_mode": "camera",
                    "source_label": "真实相机",
                    "input_source_kind": "camera_device",
                    "compression": "uncompressed_capture",
                    "input_frame_range": None,
                }

            # Validate calibration before accepting frames.
            if not calibration.get("extrinsic_current", {}).get("valid"):
                raise RuntimeError("No valid extrinsic calibration is available")
            validate_calibration_snapshot(calibration)
            self.calibration_snapshot = calibration
            self.layout_snapshot = layout
            self.marker_layout = layout.get("markers", [])

            intr = calibration["intrinsics"]
            ext = calibration["extrinsic_current"]
            camera_model = CameraModel(
                intr["camera_matrix"],
                intr["dist_coeffs"],
                ext["rvec"],
                ext["tvec"],
                resolution=(self.width, self.height),
            )
            init_R, _ = cv2.Rodrigues(np.asarray(ext["rvec"], dtype=np.float64))
            init_Cw = (-init_R.T @ np.asarray(ext["tvec"], dtype=np.float64).reshape(3, 1)).ravel()
            with self.lock:
                self._pending_camera_model = None
                self.pnp_status = {
                    "valid": bool(ext.get("valid", True)),
                    "session_id": ext.get("session_id"),
                    "reproj_error_px": float(ext["reproj_error"]) if ext.get("reproj_error") is not None else None,
                    "camera_center_m": [round(float(init_Cw[0]), 4), round(float(init_Cw[1]), 4), round(float(init_Cw[2]), 4)],
                    "detected_marker_ids": None,
                }
            tracker = MonoBallTracker()
            pred_worker = PredictionWorker(camera_model=camera_model)
            self.prediction_worker = pred_worker

            observations: deque[Tuple[float, Tuple[float, float]]] = deque(maxlen=90)
            bounce_anchor = None
            bounce_index = 0
            last_valid_pred: Optional[Dict[str, Any]] = None
            origin_ns: Optional[int] = None
            prev_ns: Optional[int] = None
            frame = probe

            while not self.stop_event.is_set():
                with self.lock:
                    if self._pending_camera_model is not None:
                        camera_model = self._pending_camera_model
                        self._pending_camera_model = None
                        pred_worker.camera_model = camera_model
                        observations.clear()
                        bounce_anchor = None
                        bounce_index = 0
                        last_valid_pred = None
                        pred_worker.reset()

                if origin_ns is None:
                    origin_ns = captured_ns
                dt_s = (captured_ns - prev_ns) * 1e-9 if prev_ns is not None else (1.0 / max(1, self.fps))
                if dt_s <= 0.0:
                    dt_s = 1.0 / max(1, self.fps)
                prev_ns = captured_ns
                t_rel_s = (captured_ns - origin_ns) * 1e-9

                # 1. Real-time critical path: MonoBallTracker 2D ONLY (never TrackNet, never blocking 3D fit).
                gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                u, v, _, track_state, _ = tracker.process_frame(gray, dt=dt_s)
                mono_available_ns = time.monotonic_ns()

                while observations and (t_rel_s - observations[0][0]) > 0.75:
                    observations.popleft()

                ball_2d = None
                if track_state == "LOCKED" and u is not None and v is not None:
                    uv = (float(u), float(v))
                    ball_2d = {"u": uv[0], "v": uv[1], "is_estimate": False, "state": "LOCKED"}
                    if observations and (t_rel_s - observations[-1][0]) > 0.12:
                        observations.clear()
                        bounce_anchor = None
                        bounce_index = 0
                        last_valid_pred = None
                    observations.append((t_rel_s, uv))

                    # Causal online ground-bounce cusp detector (2 frames after local max of v):
                    # splits the observation window at impact and anchors the post-bounce arc to the floor contact.
                    if len(observations) >= 6:
                        obs_list = list(observations)
                        k = len(obs_list) - 3
                        vk = obs_list[k][1][1]
                        local_max_v = max(obs_list[j][1][1] for j in range(k - 2, k + 3))
                        if vk >= local_max_v - 1e-6:
                            dt1 = obs_list[k][0] - obs_list[k - 3][0]
                            dt2 = obs_list[k + 2][0] - obs_list[k][0]
                            if dt1 > 1e-6 and dt2 > 1e-6:
                                slope_before = (vk - obs_list[k - 3][1][1]) / dt1
                                slope_after = (obs_list[k + 2][1][1] - vk) / dt2
                                if slope_before > 150.0 and slope_after < -150.0:
                                    bounce_index += 1
                                    t_b = obs_list[k][0]
                                    u_b, v_b = obs_list[k][1]
                                    ray_b = camera_model.pixel_to_ray(u_b, v_b)
                                    ray_pt = ray_ground_intersection(
                                        ray_b.origin_world, ray_b.direction_world, ground_y=BALL_RADIUS_M
                                    )
                                    p_ray = (
                                        np.asarray(ray_pt, dtype=np.float64).reshape(3)
                                        if ray_pt is not None and np.all(np.isfinite(ray_pt))
                                        else None
                                    )
                                    p_b = None
                                    v_pri = None
                                    if last_valid_pred and last_valid_pred.get("landing_xz_m") is not None:
                                        p_prev = np.array([
                                            float(last_valid_pred["landing_xz_m"][0]),
                                            BALL_RADIUS_M,
                                            float(last_valid_pred["landing_xz_m"][1]),
                                        ], dtype=np.float64)
                                        if p_ray is not None and float(np.linalg.norm(p_prev - p_ray)) < 0.35:
                                            p_b = 0.5 * (p_prev + p_ray)
                                        else:
                                            p_b = p_ray if p_ray is not None else p_prev
                                        lvel = last_valid_pred.get("landing_velocity_mps")
                                        if lvel is not None and len(lvel) == 3:
                                            v_pri = (
                                                0.75 * float(lvel[0]),
                                                max(0.5, -0.70 * float(lvel[1])),
                                                0.75 * float(lvel[2]),
                                            )
                                    elif p_ray is not None:
                                        p_b = p_ray

                                    if p_b is not None:
                                        bounce_anchor = (
                                            float(t_b),
                                            (float(p_b[0]), float(p_b[1]), float(p_b[2])),
                                            v_pri,
                                        )
                                    else:
                                        bounce_anchor = None
                                    observations = deque(obs_list[k + 1 :], maxlen=90)
                                    last_valid_pred = None

                    times_tuple = tuple(o[0] for o in observations)
                    pixels_tuple = tuple(o[1] for o in observations)
                    pred_worker.submit(PredictionTask(
                        basis_frame=int(frame_num),
                        basis_captured_ns=int(captured_ns),
                        origin_ns=int(origin_ns),
                        times_s=times_tuple,
                        pixels_uv=pixels_tuple,
                        observation_count=len(observations),
                        track_state=track_state,
                        clear_only=False,
                        bounce_anchor=bounce_anchor,
                        bounce_index=bounce_index,
                    ))
                elif track_state == "COAST" and u is not None and v is not None:
                    # Keep coast position clearly flagged as an estimate; never feed it to 3D fitting.
                    ball_2d = {"u": float(u), "v": float(v), "is_estimate": True, "state": "COAST"}
                else:
                    observations.clear()
                    bounce_anchor = None
                    bounce_index = 0
                    last_valid_pred = None
                    pred_worker.submit(PredictionTask(
                        basis_frame=int(frame_num),
                        basis_captured_ns=int(captured_ns),
                        origin_ns=int(origin_ns),
                        times_s=(),
                        pixels_uv=(),
                        observation_count=0,
                        track_state=track_state,
                        clear_only=True,
                        reason=f"当前无有效锁定 ({track_state})",
                    ))

                # 2. Non-blocking read of decoupled async landing prediction.
                async_pred = pred_worker.get_latest(captured_ns)
                valid_pred = (
                    async_pred["status"] == "SUCCESS"
                    and not async_pred.get("stale")
                    and async_pred.get("landing_xz_m") is not None
                )
                if valid_pred:
                    last_valid_pred = dict(async_pred)
                pred_payload = (
                    {
                        "x_land": async_pred["x_land"],
                        "z_land": async_pred["z_land"],
                        "remaining_ms": async_pred["remaining_ms"],
                        "basis_frame": async_pred["basis_frame"],
                        "basis_captured_ns": async_pred["basis_captured_ns"],
                        "available_ns": async_pred["available_ns"],
                        "status": async_pred["status"],
                        "stale": False,
                    }
                    if valid_pred
                    else None
                )
                ball_3d_payload = async_pred.get("ball_3d") if valid_pred else None

                # 3. Encode the UNMARKED raw frame to JPEG (never burn crosshairs into stored images).
                ok_enc, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if not ok_enc:
                    raise RuntimeError("Could not encode frame to JPEG")
                jpeg = encoded.tobytes()

                with self.lock:
                    counters = self._counters()
                    item = {
                        "type": "telemetry",
                        "frame": int(frame_num),
                        "timestamp_ns": int(captured_ns),
                        "available_ns": int(mono_available_ns),
                        "track_state": track_state,
                        "fit_status": async_pred["status"],
                        "fit_reason": async_pred.get("reason"),
                        "observation_count": int(len(observations)),
                        "ball_2d": ball_2d,
                        "ball_3d": ball_3d_payload,
                        "prediction": pred_payload,
                        "async_prediction": async_pred,
                        "counters": counters,
                        "pnp_status": dict(self.pnp_status) if self.pnp_status else None,
                        "source": self.source_meta["source_mode"],
                        "source_label": self.source_meta["source_label"],
                        "session_id": self.session_id,
                    }
                    self.frame_index += 1
                    self.latest_jpeg = jpeg
                    self.latest = item
                    self.recent_frames.append((int(captured_ns), jpeg, item))
                    if self.recording:
                        self._record_frame(frame, int(captured_ns), jpeg, item)
                self.publish(item)

                if self.stop_event.is_set():
                    break

                # 4. Read next frame from the active source.
                if self.trial_source is not None:
                    nxt = None
                    while nxt is None and not self.stop_event.is_set():
                        with self.lock:
                            rec_flag = self.recording
                        nxt = self.trial_source.read_next(is_recording=rec_flag, stop_event=self.stop_event)
                    if nxt is None or self.stop_event.is_set():
                        break
                    frame_num, captured_ns, frame, reset_pass = nxt
                    if reset_pass:
                        tracker.reset_background()
                        observations.clear()
                        bounce_anchor = None
                        bounce_index = 0
                        last_valid_pred = None
                        origin_ns = captured_ns
                        prev_ns = None
                        pred_worker.reset()
                        with self.lock:
                            if not self.recording:
                                self.recent_frames.clear()
                else:
                    ok, frame = self.capture.read()
                    captured_ns = time.monotonic_ns()
                    if not ok or frame is None:
                        if self.stop_event.is_set():
                            break
                        raise RuntimeError("Camera frame read failed")
                    if frame.shape[1] != self.width or frame.shape[0] != self.height:
                        raise RuntimeError("Camera resolution changed during session")
                    frame_num += 1
        except Exception as exc:
            with self.lock:
                self.error = f"{type(exc).__name__}: {exc}"
        finally:
            if self.prediction_worker is not None:
                self.prediction_worker.close()
                self.prediction_worker = None
            if self.trial_source is not None:
                self.trial_source.close()
                self.trial_source = None
            if self.capture is not None:
                self.capture.release()
                self.capture = None
            with self.lock:
                if self.recording:
                    try:
                        self._finalize_recording(trigger_review=False)
                    except Exception as exc:
                        self.error = f"Recording could not be finalized: {exc}"

    def _allocate_clip_dir(self) -> Tuple[str, Path]:
        self.output_root.mkdir(parents=True, exist_ok=True)
        base = datetime.now().strftime("session_%Y%m%d_%H%M%S_%f")
        candidate = base
        suffix = 1
        while (self.output_root / candidate).exists():
            candidate = f"{base}_{suffix}"
            suffix += 1
        clip_dir = self.output_root / candidate
        (clip_dir / "frames").mkdir(parents=True, exist_ok=False)
        return candidate, clip_dir

    def start_recording(self):
        with self.lock:
            if not self._running() or self.latest is None:
                raise RuntimeError("Camera session is not running")
            if self.recording:
                return self.status()
            clip_id, clip_dir = self._allocate_clip_dir()
            self.active_clip_id = clip_id
            self.session_dir = clip_dir
            self.recording_dropped_frames = 0
            self._last_recorded_frame_num = None

            if self.review_manager is not None:
                self.review_manager.register_clip(
                    clip_id=clip_id,
                    state=ReviewState.RECORDING,
                    source_mode=self.source_meta.get("source_mode", "camera"),
                    source_label=self.source_meta.get("source_label", "真实相机"),
                    message="正在录制原始帧与 Mono 遥测…",
                )
            else:
                write_json_atomic(clip_dir / "review_state.json", {
                    "clip_id": clip_id,
                    "state": ReviewState.RECORDING,
                    "state_label": STATE_LABELS[ReviewState.RECORDING],
                    "source_mode": self.source_meta.get("source_mode", "camera"),
                    "source_label": self.source_meta.get("source_label", "真实相机"),
                    "review_verified": False,
                    "progress": 0.0,
                    "processed_frames": 0,
                    "total_frames": 0,
                    "message": "正在录制…",
                    "created_at": utc_now_iso(),
                    "updated_at": utc_now_iso(),
                })

            # Snapshot the exact calibration used by this clip.
            if self.calibration_snapshot is not None:
                write_json_atomic(clip_dir / "calibration_snapshot.json", {
                    "clip_id": clip_id,
                    "captured_at": utc_now_iso(),
                    "source_mode": self.source_meta.get("source_mode", "camera"),
                    "camera_calib": self.calibration_snapshot,
                    "field_layout": self.layout_snapshot or {"markers": self.marker_layout},
                })

            writer = cv2.VideoWriter(
                str(clip_dir / "capture.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (self.width, self.height),
                True,
            )
            if not writer.isOpened():
                writer.release()
                raise RuntimeError("Could not create MP4 recording")
            self.writer = writer
            self.recorded_frames = []
            self.recorded_mono_rows = []
            try:
                self.csv_file = (clip_dir / "telemetry.csv").open("w", newline="", encoding="utf-8")
                self.csv_writer = csv.writer(self.csv_file)
                self.csv_writer.writerow([
                    "frame", "capture_ns", "available_ns", "track_state", "is_estimate",
                    "fit_status", "observation_count", "u_px", "v_px", "x_m", "y_m", "z_m",
                    "landing_x_m", "landing_z_m", "forecast_ms", "pred_basis_frame",
                ])
                self.ts_file = (clip_dir / "timestamps.csv").open("w", newline="", encoding="utf-8")
                self.ts_writer = csv.writer(self.ts_file)
                self.ts_writer.writerow(["frame", "monotonic_ns"])

                cutoff = self.latest["timestamp_ns"] - 2_000_000_000
                for captured_ns, jpeg, item in list(self.recent_frames):
                    if captured_ns < cutoff:
                        continue
                    decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if decoded is None:
                        raise RuntimeError("Could not decode a pre-roll frame")
                    self._record_frame(decoded, captured_ns, jpeg, item)
            except Exception:
                self._close_recording()
                self.recorded_frames = []
                self.recorded_mono_rows = []
                raise
            self.recording = True
            return self.status()

    def _record_frame(self, frame, captured_ns, jpeg, item):
        fnum = int(item["frame"])
        if self._last_recorded_frame_num is not None:
            gap = fnum - self._last_recorded_frame_num - 1
            if gap > 0:
                self.recording_dropped_frames += gap
        self._last_recorded_frame_num = fnum

        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        self.writer.write(frame)
        (self.session_dir / "frames" / f"{fnum}.jpg").write_bytes(jpeg)
        self.csv_writer.writerow(self._csv_row(captured_ns, item))
        if self.ts_writer is not None:
            self.ts_writer.writerow([fnum, int(captured_ns)])
        self.recorded_frames.append(self._replay_row(captured_ns, item))

    def _close_recording(self):
        self.recording = False
        csv_file, ts_file, writer = self.csv_file, self.ts_file, self.writer
        self.csv_file = self.csv_writer = self.ts_file = self.ts_writer = self.writer = None
        try:
            if csv_file is not None:
                csv_file.flush()
                csv_file.close()
        finally:
            try:
                if ts_file is not None:
                    ts_file.flush()
                    ts_file.close()
            finally:
                if writer is not None:
                    writer.release()

    def _replay_url(self):
        if self.session_dir and not self.recording and (self.session_dir / "manifest.json").is_file():
            return f"/shot_replay.html?manifest=recordings/{self.session_dir.name}/manifest.json"
        return self.last_replay_url

    @staticmethod
    def _replay_row(captured_ns, item):
        ball2d, ball3d, prediction = item.get("ball_2d"), item.get("ball_3d"), item.get("prediction")
        async_pred = item.get("async_prediction")
        is_estimate = bool(ball2d.get("is_estimate")) if isinstance(ball2d, dict) else (item.get("track_state") == "COAST")
        observed_uv = [ball2d["u"], ball2d["v"]] if (ball2d and not is_estimate) else None
        estimate_uv = [ball2d["u"], ball2d["v"]] if (ball2d and is_estimate) else None
        return {
            "frame": int(item["frame"]),
            "capture_ns": int(captured_ns),
            "available_ns": int(item.get("available_ns", 0)),
            "segment": "live",
            "state": item["track_state"],
            "mono_is_estimate": is_estimate,
            "observed_uv": observed_uv,
            "estimate_uv": estimate_uv,
            "observation_count": item["observation_count"],
            "fit_status": item["fit_status"],
            "fit_reason": item.get("fit_reason"),
            "position_m": [ball3d["x"], ball3d["y"], ball3d["z"]] if ball3d else None,
            "prediction": (
                {
                    "landing_xz_m": [prediction["x_land"], prediction["z_land"]],
                    "remaining_ms": prediction["remaining_ms"],
                    "basis_frame": prediction.get("basis_frame"),
                    "basis_captured_ns": prediction.get("basis_captured_ns"),
                    "available_ns": prediction.get("available_ns"),
                }
                if prediction and prediction.get("remaining_ms") is not None
                else None
            ),
            "async_prediction": dict(async_pred) if isinstance(async_pred, dict) else None,
        }

    @staticmethod
    def _csv_row(captured_ns, item):
        ball2d, ball3d, prediction = item.get("ball_2d"), item.get("ball_3d"), item.get("prediction")
        is_estimate = bool(ball2d.get("is_estimate")) if isinstance(ball2d, dict) else (item.get("track_state") == "COAST")
        return [
            item["frame"],
            captured_ns,
            item["available_ns"],
            item["track_state"],
            1 if is_estimate else 0,
            item["fit_status"],
            item["observation_count"],
            ball2d.get("u") if ball2d else None,
            ball2d.get("v") if ball2d else None,
            ball3d.get("x") if ball3d else None,
            ball3d.get("y") if ball3d else None,
            ball3d.get("z") if ball3d else None,
            prediction.get("x_land") if prediction else None,
            prediction.get("z_land") if prediction else None,
            prediction.get("remaining_ms") if prediction else None,
            prediction.get("basis_frame") if prediction else None,
        ]

    def _finalize_recording(self, trigger_review: bool) -> Optional[str]:
        """Seal all recording files on disk before allowing any offline review task to read them."""
        clip_dir = self.session_dir
        clip_id = clip_dir.name if clip_dir is not None else self.active_clip_id
        if clip_dir is not None and self.recording and self.review_manager is not None and clip_id:
            try:
                self.review_manager.update_clip(
                    clip_id,
                    state=ReviewState.SAVING,
                    message="正在封存视频、无标记图像与遥测记录…",
                )
            except KeyError:
                pass

        self._close_recording()

        if not (clip_dir and self.recorded_frames):
            return None

        target = clip_dir / "manifest.json"
        if not target.is_file():
            origin_ns = int(self.recorded_frames[0]["capture_ns"])
            rows: List[Dict[str, Any]] = []
            missing_frames: List[int] = []
            prev_row = None
            for raw_row in self.recorded_frames:
                row = dict(raw_row)
                if prev_row is not None:
                    if row["frame"] <= prev_row["frame"] or row["capture_ns"] <= prev_row["capture_ns"]:
                        raise RuntimeError("Recording has non-increasing frames or non-increasing timestamps")
                    if row["frame"] > prev_row["frame"] + 1:
                        missing_frames.extend(range(prev_row["frame"] + 1, row["frame"]))
                prev_row = row
                row["capture_s"] = (row["capture_ns"] - origin_ns) / 1_000_000_000
                rows.append(row)

            mono_rows = [dict(r) for r in rows]
            manifest_rows = []
            for r in rows:
                mr = dict(r)
                mr.pop("capture_ns", None)
                mr.pop("available_ns", None)
                manifest_rows.append(mr)

            initial_review_status = ReviewState.SAVING if trigger_review else ReviewState.UNREVIEWED
            mono_doc = {
                "schema_version": 1,
                "clip_id": clip_id,
                "created_at": utc_now_iso(),
                "source_meta": dict(self.source_meta),
                "frame_size": [self.width, self.height],
                "clock": "monotonic_ns after frame read",
                "tracker": "MonoBallTracker v2 · live causal",
                "counters": self._counters(),
                "missing_frames": missing_frames,
                "frames": mono_rows,
            }
            write_json_atomic(clip_dir / "mono_realtime.json", mono_doc)

            manifest = {
                "schema_version": 1,
                "group": clip_id,
                "shot_id": "live",
                "session_id": clip_id,
                "clip_id": clip_id,
                "source_meta": dict(self.source_meta),
                "frame_size": [self.width, self.height],
                "source_frame_count": rows[-1]["frame"] + 1,
                "clock": "monotonic_ns after camera read",
                "tracker": "MonoBallTracker v2 · live session",
                "start_frame": rows[0]["frame"],
                "contact_frame": -1,
                "markers": self.marker_layout,
                "missing_frames": missing_frames,
                "counters": self._counters(),
                "review_status": initial_review_status,
                "review_verified": False,
                "failed_stage": None,
                "failure_reason": None,
                "frames": manifest_rows,
                "reconstruction": {"status": "NOT_COMPUTED", "reason": "No hindsight fit was run", "points": []},
                "reference": None,
            }
            write_json_atomic(target, manifest)

            replay_url = f"/shot_replay.html?manifest=recordings/{clip_id}/manifest.json"
            self.last_clip_id = clip_id
            self.last_replay_url = replay_url

            if self.review_manager is not None:
                if clip_id not in {c["clip_id"] for c in self.review_manager.list_clips()}:
                    self.review_manager.register_clip(
                        clip_id=clip_id,
                        state=initial_review_status,
                        source_mode=self.source_meta.get("source_mode", "camera"),
                        source_label=self.source_meta.get("source_label", "真实相机"),
                        total_frames=len(rows),
                        message="已封存，等待复核" if trigger_review else "已保存（未复核）",
                        replay_url=replay_url,
                    )
                else:
                    self.review_manager.update_clip(
                        clip_id,
                        state=initial_review_status,
                        total_frames=len(rows),
                        message="已封存，等待复核" if trigger_review else "已保存（未复核）",
                        replay_url=replay_url,
                    )
            else:
                write_json_atomic(clip_dir / "review_state.json", {
                    "clip_id": clip_id,
                    "state": initial_review_status,
                    "state_label": STATE_LABELS[initial_review_status],
                    "source_mode": self.source_meta.get("source_mode", "camera"),
                    "source_label": self.source_meta.get("source_label", "真实相机"),
                    "review_verified": False,
                    "progress": 0.0,
                    "processed_frames": 0,
                    "total_frames": len(rows),
                    "message": "已封存，等待复核" if trigger_review else "已保存（未复核）",
                    "failed_stage": None,
                    "failure_reason": None,
                    "replay_url": replay_url,
                    "created_at": utc_now_iso(),
                    "updated_at": utc_now_iso(),
                })

        return clip_id

    def stop_recording(self):
        with self.lock:
            self._finalize_recording(trigger_review=False)
            self.active_clip_id = None
            return self.status()

    def pause_recording_and_review(self) -> Dict[str, Any]:
        """Seal the active recording and enqueue offline review WITHOUT stopping the camera."""
        with self.control_lock:
            with self.lock:
                if not self.recording:
                    # Idempotent guard: duplicate click while/after sealing returns existing clip state.
                    if self.last_clip_id and self.review_manager is not None:
                        try:
                            existing = self.review_manager.get_clip(self.last_clip_id)
                            if existing.get("state") in (ACTIVE_STATES | {ReviewState.READY}):
                                return {
                                    "clip": existing,
                                    "live_status": self.status(),
                                    "duplicate": True,
                                }
                        except KeyError:
                            pass
                    raise RuntimeError("当前未在录制，无法暂停录制并复核")

                clip_id = self._finalize_recording(trigger_review=True)
                self.active_clip_id = None
                if not clip_id:
                    raise RuntimeError("录制片段没有保存任何帧，无法启动复核")
                # Clear session_dir reference so the next recording always creates a brand-new clip directory.
                self.session_dir = None

            if self.review_manager is None:
                clip_dir = self.output_root / clip_id
                mark_manifest_unreviewed_or_failed(
                    clip_dir,
                    ReviewState.FAILED,
                    ReviewState.PENDING_REVIEW,
                    "离线复核队列未初始化",
                )
                raise RuntimeError("离线复核服务未初始化")

            clip_state, duplicate = self.review_manager.enqueue(clip_id)
            return {
                "clip": clip_state,
                "live_status": self.status(),
                "duplicate": duplicate,
            }

    def reestimate_extrinsic(
        self,
        sample_count: int = 8,
        min_markers: int = 4,
        max_reproj_error: float = 2.0,
        min_cam_height: float = 0.5,
        max_cam_height: float = 5.0,
    ) -> Dict[str, Any]:
        """Re-estimate camera extrinsics from recent live camera frames without wiping valid config on failure."""
        import uuid
        proj_root = str(Path(__file__).resolve().parent.parent.parent)
        if proj_root not in sys.path:
            sys.path.insert(0, proj_root)
        from src.calibrate import (
            check_non_collinear,
            detect_aruco_markers,
            get_aruco_detector,
            refine_marker_edges,
            solve_marker_pose,
        )
        from src.calibration_manager import CalibrationManager
        from src.camera_geometry import CameraModel

        with self.lock:
            if not self._running():
                raise RuntimeError("请先启动真实相机预览后再重估外参")
            if self.source_mode != "camera":
                raise RuntimeError("当前为归档测试输入，仅真实相机模式支持在线外参重估")
            if not self.recent_frames:
                raise RuntimeError("暂无可用相机帧，请稍候再试")
            recent_jpegs = [entry[1] for entry in list(self.recent_frames)[-max(1, int(sample_count)):]]

        decoded_frames: List[np.ndarray] = []
        for raw in recent_jpegs:
            arr = np.frombuffer(raw, dtype=np.uint8)
            im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if im is not None:
                decoded_frames.append(im)
        if not decoded_frames:
            raise RuntimeError("无法解码当前相机预览帧")

        frame = (
            np.median(np.stack(decoded_frames, axis=0), axis=0).astype(np.uint8)
            if len(decoded_frames) >= 3
            else decoded_frames[-1]
        )
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        mgr = CalibrationManager(config_dir=self.config_dir)
        mtx, dist, _ = mgr.load_intrinsics()
        if mtx is None:
            return {
                "success": False,
                "error": "未找到相机内参，无法执行外参标定",
                "detected_marker_ids": [],
                "frames_used": len(decoded_frames),
            }
        layout = mgr.load_field_layout()
        if not layout:
            return {
                "success": False,
                "error": "未找到场地 ArUco 布局配置 (field_layout.json)",
                "detected_marker_ids": [],
                "frames_used": len(decoded_frames),
            }

        det, adict, params = get_aruco_detector()
        corners, ids, _ = detect_aruco_markers(gray, det, adict, params)
        if ids is None or len(ids) == 0:
            return {
                "success": False,
                "error": "画面中未检测到 ArUco 标记，请检查补光与相机朝向（已保留原外参）",
                "detected_marker_ids": [],
                "frames_used": len(decoded_frames),
            }

        smoothed = cv2.GaussianBlur(gray, (3, 3), 0.8)
        valid_ids: List[int] = []
        centers_world: List[np.ndarray] = []
        all_obj: List[np.ndarray] = []
        all_img: List[np.ndarray] = []
        for i, mid_raw in enumerate(ids):
            mid = int(mid_raw)
            if mid in layout and mid not in valid_ids:
                spec = layout[mid]
                c_ref = refine_marker_edges(smoothed, corners[i])
                valid_ids.append(mid)
                centers_world.append(spec.center_world_m)
                for p3, p2 in zip(spec.corners_world_m, c_ref):
                    all_obj.append(p3)
                    all_img.append(p2)

        if len(valid_ids) < min_markers:
            return {
                "success": False,
                "error": f"有效已知标记不足（检出 {len(valid_ids)} 个，至少需要 {min_markers} 个；已保留原外参）",
                "detected_marker_ids": sorted(valid_ids),
                "frames_used": len(decoded_frames),
            }
        if not check_non_collinear(centers_world):
            return {
                "success": False,
                "error": "检出标记接近共线，几何条件不足（已保留原外参）",
                "detected_marker_ids": sorted(valid_ids),
                "frames_used": len(decoded_frames),
            }

        obj_pts = np.ascontiguousarray(all_obj, dtype=np.float32)
        img_pts = np.ascontiguousarray(all_img, dtype=np.float64)
        try:
            best_r, best_t, errors = solve_marker_pose(
                obj_pts, img_pts, mtx, dist, min_cam_height, max_cam_height
            )
        except ValueError as exc:
            return {
                "success": False,
                "error": f"PnP 求解未找到有效解：{exc}（已保留原外参）",
                "detected_marker_ids": sorted(valid_ids),
                "frames_used": len(decoded_frames),
            }

        reproj_error = float(errors.mean())
        rms_error = float(np.sqrt(np.mean(errors ** 2)))
        R_mat, _ = cv2.Rodrigues(best_r)
        Cw = (-R_mat.T @ best_t).ravel()
        cam_h = float(Cw[1])
        if not (min_cam_height <= cam_h <= max_cam_height):
            return {
                "success": False,
                "error": f"相机高度 Yw={cam_h:.3f}m 超出合理范围 [{min_cam_height}, {max_cam_height}]m（已保留原外参）",
                "detected_marker_ids": sorted(valid_ids),
                "frames_used": len(decoded_frames),
            }
        if reproj_error > max_reproj_error:
            return {
                "success": False,
                "error": f"重投影误差 {reproj_error:.3f}px 超过阈值 {max_reproj_error:.1f}px（已保留原外参）",
                "detected_marker_ids": sorted(valid_ids),
                "frames_used": len(decoded_frames),
                "reproj_error_px": round(reproj_error, 4),
            }

        marker_errors = {
            str(mid): round(float(grp.mean()), 4)
            for mid, grp in zip(valid_ids, errors.reshape(-1, 4))
        }
        new_session_id = f"session_{uuid.uuid4().hex[:8]}"
        mgr.save_extrinsic(new_session_id, best_r, best_t, reproj_error, is_valid=True)

        new_camera_model = CameraModel(
            mtx,
            dist,
            best_r,
            best_t,
            resolution=(self.width, self.height),
        )
        new_calib = read_json(mgr.calib_file)
        pnp_info = {
            "valid": True,
            "session_id": new_session_id,
            "reproj_error_px": round(reproj_error, 4),
            "rms_error_px": round(rms_error, 4),
            "camera_center_m": [round(float(Cw[0]), 4), round(float(Cw[1]), 4), round(float(Cw[2]), 4)],
            "detected_marker_ids": sorted(valid_ids),
            "marker_errors_px": marker_errors,
            "frames_used": len(decoded_frames),
        }
        with self.lock:
            self.calibration_snapshot = new_calib
            self.pnp_status = pnp_info
            self._pending_camera_model = new_camera_model

        return {"success": True, **pnp_info}
