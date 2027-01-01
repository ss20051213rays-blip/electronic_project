"""Build frame-indexed video stills and telemetry for the offline Hawk-Eye page."""

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
ARCHIVE = PROJECT.parent / "现场记录"
DEFAULT_GROUP = "23_试抛03"
DEFAULT_OUTPUT = PROJECT / "web_ui" / "replay_data" / "trial23"
sys.path.insert(0, str(PROJECT))

from src.calibration_manager import CalibrationManager
from src.camera_geometry import CameraModel, ray_ground_intersection
from src.mono_tracker import MonoBallTracker
from src.trajectory_fitter import GravityTrajectoryFitter


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def read_times(path):
    rows = csv_rows(path)
    if not rows or any(int(row["frame"]) != i for i, row in enumerate(rows)):
        raise ValueError("Capture frame numbers must be contiguous from 0")
    ns = [int(row["monotonic_ns"]) for row in rows]
    times = np.array([float(row["t"]) for row in rows])
    if not np.all(np.diff(times) > 0) or not np.allclose(
        times, [(value - ns[0]) * 1e-9 for value in ns], rtol=0, atol=1e-9
    ):
        raise ValueError("Capture times must match the strictly increasing monotonic clock")
    return times


def replay_telemetry(raw, times, camera, start, contact, first, last):
    tracker = MonoBallTracker()
    fitter = GravityTrajectoryFitter()
    points, indices, records = [], [], []
    for frame in range(last + 1):
        dt = times[frame] - times[frame - 1] if frame else 1 / 120
        u, v, _, state, _ = tracker.process_frame(raw[frame], dt=dt)
        if frame < first:
            continue
        segment = "before" if frame < start else "flight" if frame < contact else "after"
        observed = [float(u), float(v)] if state == "LOCKED" else None
        record = dict(frame=frame, capture_s=float(times[frame]), segment=segment,
                      state=state, observed_uv=observed, observation_count=None,
                      fit_status=None, fit_reason=None, position_m=None, prediction=None)
        records.append(record)
        if segment != "flight":
            continue
        if observed is None:
            record.update(observation_count=len(indices), fit_status="NO_LOCKED_UPDATE")
            continue
        points.append(observed)
        indices.append(frame)
        result = fitter.fit_from_pixels(times[indices], points, camera)
        record.update(observation_count=len(indices), fit_status=result.status,
                      fit_reason=result.failure_reason)
        if not result.success:
            continue
        remaining = (result.landing_time - times[frame]) * 1000
        if remaining <= 0:
            record.update(fit_status="PAST", fit_reason="Predicted impact is not in the future")
            continue
        record.update(position_m=result.position_at(times[frame]).tolist(), prediction=dict(
            landing_xz_m=result.landing_point[[0, 2]].tolist(), remaining_ms=float(remaining)))

    # This layer can see the complete pre-impact arc. It never mutates any causal record.
    reconstruction = fitter.fit_from_pixels(times[indices], points, camera)
    full_arc = dict(status=reconstruction.status, reason=reconstruction.failure_reason, points=[])
    if reconstruction.success:
        frames = np.arange(indices[0], indices[-1] + 1)
        full_arc["points"] = [dict(frame=int(frame), position_m=position.tolist()) for frame, position in
                              zip(frames, reconstruction.position_at(times[frames]))]
    return records, full_arc


def write_views(video, raw_shape, first, last, out):
    """Decode the original in display order; no seek, resampling, or frame-rate conversion."""
    reader = cv2.VideoCapture(str(video))
    if not reader.isOpened():
        raise ValueError(f"Cannot open original video: {video}")
    count = 0
    try:
        while reader.grab():
            if first <= count <= last:
                ok, frame = reader.retrieve()
                if not ok or frame.shape[:2] != raw_shape[1:]:
                    raise ValueError(f"Invalid decoded image at source frame {count}")
                if not cv2.imwrite(str(out / f"{count}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                    raise OSError(f"Cannot export source frame {count}")
            count += 1
    finally:
        reader.release()
    if count != raw_shape[0]:
        raise ValueError(f"Video/raw frame count mismatch: {count} vs {raw_shape[0]}")


def build(trial, video, output, first=None, last=None):
    if output.exists():
        raise FileExistsError(f"Replay output already exists; select a new path: {output}")
    times = read_times(trial / "时间戳.csv")
    raw = np.load(trial / "灰度原帧.npy", mmap_mode="r")
    if raw.ndim != 3 or raw.dtype != np.uint8 or len(raw) != len(times):
        raise ValueError("Expected one original uint8 grayscale image per capture timestamp")
    intervals = csv_rows(trial / "试抛区间.csv")
    if len(intervals) != 1:
        raise ValueError("Replay builder currently handles one annotated free-flight interval")
    shot = intervals[0]
    start, contact = int(shot["start"]), int(shot["contact"])
    first = max(0, start - 11) if first is None else first
    last = min(len(times) - 1, contact + 43) if last is None else last
    if not 0 <= first <= start < contact <= last < len(times):
        raise ValueError("Clip range must contain the complete annotated flight and contact frame")

    metadata = json.loads((trial / "录制结果.json").read_text(encoding="utf8"))
    calibration = json.loads((trial / "camera_calib.json").read_text(encoding="utf8"))
    layout = json.loads((trial / "field_layout.json").read_text(encoding="utf8"))
    extrinsic = calibration["extrinsic_current"]
    if not extrinsic["valid"] or extrinsic["session_id"] != metadata["session_id"]:
        raise ValueError("Recording and valid calibration snapshot must share a session")
    if metadata["frames"] != len(times):
        raise ValueError("Recording metadata and time series frame counts disagree")
    camera = CameraModel.from_calibration_manager(CalibrationManager(config_dir=trial))
    records, full_arc = replay_telemetry(raw, times, camera, start, contact, first, last)
    ray = camera.pixel_to_ray(float(shot["u"]), float(shot["v"]))
    ground = np.asarray(ray_ground_intersection(ray.origin_world, ray.direction_world, ground_y=0))
    if ground.shape != (3,) or not np.isfinite(ground).all():
        raise ValueError("Invalid ground reference annotation")

    manifest = dict(schema_version=1, group=trial.name, shot_id=shot["ball"],
                    session_id=metadata["session_id"], frame_size=[raw.shape[2], raw.shape[1]],
                    source_frame_count=len(times), clock=metadata["clock"],
                    tracker="MonoBallTracker v2 · 全图离线复跑", start_frame=start, contact_frame=contact,
                    markers=layout["markers"], frames=records, reconstruction=full_arc,
                    reference=dict(source="video_estimate", frame=contact,
                                   pixel=[float(shot["u"]), float(shot["v"])],
                                   landing_xz_m=ground[[0, 2]].tolist()))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        bundle = Path(scratch) / "bundle"
        (bundle / "frames").mkdir(parents=True)
        write_views(video, raw.shape, first, last, bundle / "frames")
        (bundle / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf8")
        bundle.rename(output)
    print(f"{trial.name} · F{first}–F{last} · {len(records)} frames → {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, default=ARCHIVE / "采集记录" / DEFAULT_GROUP)
    parser.add_argument("--video", type=Path, default=ARCHIVE / "视频" / DEFAULT_GROUP / "试抛.mp4")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--first-frame", type=int)
    parser.add_argument("--last-frame", type=int)
    args = parser.parse_args()
    build(args.trial, args.video, args.output, args.first_frame, args.last_frame)
