#!/usr/bin/env python3
"""
scripts/auto_label_mono.py

Stage 2 pseudo-label generator for high-FPS monochrome toss recordings.
Uses MonoBallTracker v2 (`src/mono_tracker.py`) and enforces strict Stage 2 rules:
  1. ONLY `state == "LOCKED"` (true visual detections) are exported as positive (`visibility = 1`).
  2. `state == "COAST"` (Kalman extrapolations) and `"WARMUP"` are marked `visibility = -1`
     so `TrackNet_Training/gt_gen.py` excludes them completely (never leaked as positive OR vis=0).
  3. High-FPS clips (e.g. 120 FPS) are phase-strided to `--target-fps` (default 30 FPS ~ 33.3ms)
     so consecutive triplets match TrackNet's temporal displacement scale.
  4. Frames are saved as 3-channel grayscale (R=G=B) at 1280x720 with streaming two-pass I/O.
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.mono_tracker import MonoBallTracker  # noqa: E402


LABEL_FIELDNAMES = ["file name", "visibility", "x-coordinate", "y-coordinate", "status"]


def load_timestamps(csv_path: Path) -> Dict[int, float]:
    mapping: Dict[int, float] = {}
    if not csv_path.is_file():
        return mapping
    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                mapping[int(row["frame"])] = float(row["t"])
            except (KeyError, ValueError, TypeError):
                continue
    return mapping


def to_grayscale_3ch(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def map_tracker_state_to_label(state: str, x: Optional[float], y: Optional[float]) -> Tuple[int, str, str, int]:
    """
    Map MonoBallTracker state to (visibility, x_str, y_str, status).
    Strict Stage 2 rule:
      - LOCKED -> visibility=1
      - COAST / WARMUP -> visibility=-1 (excluded from supervision)
      - SEARCHING -> visibility=0 (true empty background frame)
    """
    if state == "LOCKED" and x is not None and y is not None:
        return 1, f"{x:.2f}", f"{y:.2f}", 0
    if state in ("COAST", "WARMUP"):
        return -1, "", "", 0
    return 0, "", "", 0


def process_video_to_clips(
    video_path: Path,
    output_dir: Path,
    timestamp_csv: Optional[Path] = None,
    target_fps: float = 30.0,
    target_width: int = 1280,
    target_height: int = 720,
    var_threshold: float = 26.0,
    min_locked_frames: int = 5,
    single_phase: bool = False,
    img_ext: str = "jpg",
    save_preview_path: Optional[Path] = None,
) -> Dict:
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if timestamp_csv is None:
        candidate = video_path.parent / f"{video_path.stem}_timestamps.csv"
        if candidate.is_file():
            timestamp_csv = candidate
    ts_map = load_timestamps(timestamp_csv) if timestamp_csv else {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = raw_fps if raw_fps > 0 else 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    tracker = MonoBallTracker(var_threshold=var_threshold)
    frame_records: List[Dict] = []
    prev_t: Optional[float] = None
    idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            t_sec = ts_map[idx] if idx in ts_map else float(idx / fps)
            dt = (t_sec - prev_t) if prev_t is not None else (1.0 / fps)
            dt = float(np.clip(dt, 1.0 / 300.0, 0.2))
            prev_t = t_sec

            x, y, _, state, _ = tracker.process_frame(frame, dt=dt)
            sx = (float(target_width) / float(orig_w)) if orig_w > 0 else 1.0
            sy = (float(target_height) / float(orig_h)) if orig_h > 0 else 1.0
            x_scaled = float(x * sx) if x is not None else None
            y_scaled = float(y * sy) if y is not None else None

            vis, x_str, y_str, status = map_tracker_state_to_label(state, x_scaled, y_scaled)
            frame_records.append(
                {
                    "frame": idx,
                    "t": t_sec,
                    "state": state,
                    "vis": vis,
                    "x_str": x_str,
                    "y_str": y_str,
                    "status": status,
                    "x_val": x_scaled,
                    "y_val": y_scaled,
                }
            )
            idx += 1
    finally:
        cap.release()

    total_frames = len(frame_records)
    if total_frames >= 2 and (frame_records[-1]["t"] - frame_records[0]["t"]) > 0:
        measured_fps = (total_frames - 1) / (frame_records[-1]["t"] - frame_records[0]["t"])
    else:
        measured_fps = fps

    stride = max(1, int(round(measured_fps / max(1.0, target_fps))))
    num_phases = 1 if single_phase else stride

    qualifying_phases: List[int] = []
    phase_rows: Dict[int, List[Dict]] = {}
    frame_to_targets: Dict[int, List[Tuple[int, str]]] = {}

    for phase in range(num_phases):
        sub_recs = frame_records[phase::stride]
        locked_cnt = sum(1 for r in sub_recs if r["state"] == "LOCKED")
        if locked_cnt < min_locked_frames or len(sub_recs) < 3:
            continue
        qualifying_phases.append(phase)
        clip_name = f"clip_{video_path.stem}_p{phase}"
        clip_dir = output_dir / clip_name
        clip_dir.mkdir(parents=True, exist_ok=True)
        rows_out = []
        for out_idx, rec in enumerate(sub_recs):
            fname = f"{out_idx:04d}.{img_ext}"
            rows_out.append(
                {
                    "file name": fname,
                    "visibility": str(rec["vis"]),
                    "x-coordinate": rec["x_str"],
                    "y-coordinate": rec["y_str"],
                    "status": str(rec["status"]),
                }
            )
            frame_to_targets.setdefault(rec["frame"], []).append((phase, str(clip_dir / fname)))
        phase_rows[phase] = rows_out
        with open(clip_dir / "Label.csv", mode="w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=LABEL_FIELDNAMES, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows_out)

    # Pass 2: stream frames once to disk only for qualifying phases (plus optional preview)
    preview_writer = None
    if save_preview_path is not None:
        save_preview_path = Path(save_preview_path)
        save_preview_path.parent.mkdir(parents=True, exist_ok=True)
        preview_writer = cv2.VideoWriter(
            str(save_preview_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            min(30.0, measured_fps),
            (target_width, target_height),
        )

    if frame_to_targets or preview_writer is not None:
        cap2 = cv2.VideoCapture(str(video_path))
        cur_idx = 0
        try:
            while True:
                ret, frame = cap2.read()
                if not ret or frame is None:
                    break
                targets = frame_to_targets.get(cur_idx)
                if targets or preview_writer is not None:
                    gray3 = to_grayscale_3ch(frame)
                    if gray3.shape[1] != target_width or gray3.shape[0] != target_height:
                        gray3 = cv2.resize(gray3, (target_width, target_height))
                    if targets:
                        for _, out_img_path in targets:
                            cv2.imwrite(out_img_path, gray3)
                    if preview_writer is not None and cur_idx < len(frame_records):
                        rec = frame_records[cur_idx]
                        vis_img = gray3.copy()
                        st = rec["state"]
                        if st == "LOCKED" and rec["x_val"] is not None:
                            pt = (int(round(rec["x_val"])), int(round(rec["y_val"])))
                            cv2.circle(vis_img, pt, 10, (0, 255, 0), 2)
                        elif st == "COAST":
                            cv2.putText(vis_img, "COAST (EXCLUDED)", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                        cv2.putText(vis_img, f"f={cur_idx} state={st} vis={rec['vis']}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                        preview_writer.write(vis_img)
                cur_idx += 1
        finally:
            cap2.release()
            if preview_writer is not None:
                preview_writer.release()

    return {
        "video": str(video_path),
        "timestamp_csv": str(timestamp_csv) if timestamp_csv else None,
        "measured_fps": round(measured_fps, 3),
        "stride": stride,
        "total_frames": total_frames,
        "locked_frames": sum(1 for r in frame_records if r["state"] == "LOCKED"),
        "coast_excluded_frames": sum(1 for r in frame_records if r["state"] == "COAST"),
        "warmup_excluded_frames": sum(1 for r in frame_records if r["state"] == "WARMUP"),
        "searching_neg_frames": sum(1 for r in frame_records if r["state"] == "SEARCHING"),
        "exported_clips": [f"clip_{video_path.stem}_p{p}" for p in qualifying_phases],
    }


def _collect_videos(inputs: Sequence[str]) -> List[Path]:
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    videos: List[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_file():
            videos.append(p)
        elif p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in exts:
                    videos.append(child)
        else:
            raise FileNotFoundError(f"Input path does not exist: {raw}")
    return videos


def main():
    parser = argparse.ArgumentParser(
        description="Convert monochrome toss videos into LOCKED-only TrackNet_Training Label.csv clips."
    )
    parser.add_argument("--input", nargs="+", required=True, help="Video file(s) or directory of training videos")
    parser.add_argument("--timestamp-csv", default=None, help="Optional explicit timestamp CSV (for single-video input)")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT.parent / "TrackNet_Training" / "datasets" / "mono_self"),
        help="Output clip root directory",
    )
    parser.add_argument("--target-fps", type=float, default=30.0, help="Target temporal rate for 3-frame stacking")
    parser.add_argument("--width", type=int, default=1280, help="Output frame width")
    parser.add_argument("--height", type=int, default=720, help="Output frame height")
    parser.add_argument("--var-threshold", type=float, default=26.0, help="MonoBallTracker MOG2 sensitivity")
    parser.add_argument("--min-locked-frames", type=int, default=5, help="Minimum LOCKED frames to export a clip")
    parser.add_argument("--single-phase", action="store_true", help="Export only phase 0 instead of all stride phases")
    parser.add_argument("--save-preview", default=None, help="Optional MP4 path to render spot-check preview")
    args = parser.parse_args()

    videos = _collect_videos(args.input)
    if not videos:
        print("[Error] No video files found in --input.")
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ts_override = Path(args.timestamp_csv) if args.timestamp_csv and len(videos) == 1 else None

    summaries = []
    for idx, vid in enumerate(videos):
        preview_p = Path(args.save_preview) if (args.save_preview and idx == 0) else None
        res = process_video_to_clips(
            video_path=vid,
            output_dir=output_dir,
            timestamp_csv=ts_override,
            target_fps=args.target_fps,
            target_width=args.width,
            target_height=args.height,
            var_threshold=args.var_threshold,
            min_locked_frames=args.min_locked_frames,
            single_phase=args.single_phase,
            save_preview_path=preview_p,
        )
        summaries.append(res)
        print(
            f"[auto_label] {vid.name}: total={res['total_frames']}, LOCKED={res['locked_frames']}, "
            f"COAST_excluded={res['coast_excluded_frames']}, clips={len(res['exported_clips'])}"
        )

    summary_path = output_dir / "auto_label_summary.json"
    with open(summary_path, mode="w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)
    print(f"[auto_label] Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
