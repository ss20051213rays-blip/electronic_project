#!/usr/bin/env python3
"""
scripts/infer_offline.py

阶段二标准化离线推理脚本：
1. 逐帧运行 TrackNet 检测，并生成包含检测器版本的标准化结构输出；
2. 规范首尾帧 warmup/insufficient_frames、漏检 missed、检出 detected、无效帧 invalid_frame；
3. CSV 格式严格规范为: frame,t,u,v,conf,status,detector_version；
4. 若存在录制配对时间戳 CSV 则精确对齐物理时间戳，若无则按帧率推算物理时间；
5. 动态时间跨度抽取策略 (Dynamic 33ms Frame Striding)：根据时间戳动态向前寻找最接近
   t-33.3ms 和 t-66.6ms 的历史帧对，使 60fps/120fps/可变帧率录像输入 TrackNet 时球体运动位移量级与训练集保持一致；
6. 支持多种时间跨度抽取策略 (--stride dynamic / fixed:N / 1)；
7. 可选导出可视化叠加视频 (--save-vis)。
"""

import os
import sys
import csv
import argparse
import logging
from pathlib import Path
from typing import Optional, Dict, List, Any, Tuple
from collections import deque

# Setup project import paths
script_path = Path(__file__).resolve()
project_root = script_path.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import cv2
import numpy as np
from src.tracknet_detector import TrackNetDetector
from src.mono_tracker import MonoBallTracker

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("infer_offline")


def load_timestamp_csv(csv_path: Path) -> Dict[int, float]:
    """
    Load paired recording timestamp CSV.
    Expected CSV columns: frame, t, hw_t_ms, sys_t_ns, dt_ms
    Returns:
        dict mapping frame_idx (int) -> physical timestamp t (float in seconds)
    """
    mapping = {}
    if not csv_path.exists():
        logger.warning(f"Timestamp CSV not found at {csv_path}")
        return mapping

    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                frame_idx = int(row["frame"])
                t_val = float(row["t"])
                mapping[frame_idx] = t_val
            except (ValueError, KeyError) as e:
                logger.debug(f"Skipping malformed row in timestamp CSV: {e}")
    logger.info(f"Loaded {len(mapping)} physical timestamps from {csv_path}")
    return mapping


def find_dynamic_stride_indices(
    history: List[Tuple[int, float]],
    target_dt_33: float = 0.033333,
    tolerance: float = 0.045
) -> Optional[Tuple[int, int]]:
    """
    Find past frame indices in history closest to t - 33.3ms and t - 66.6ms.
    history is a list of (history_pos, t_sec), where the last element is the current frame.
    Guarantees strict chronological ordering: idx_preprev < idx_prev < current_frame.

    Returns:
        (idx_preprev, idx_prev) within history list, or None if insufficient history.
    """
    if len(history) < 3:
        return None

    curr_idx, curr_t = history[-1]
    t_target_prev = curr_t - target_dt_33
    t_target_preprev = curr_t - 2.0 * target_dt_33

    # 1. Find best_prev among all past frames prior to current frame
    best_prev = None
    min_diff_prev = float("inf")
    for pos in range(len(history) - 1):
        _, t_hist = history[pos]
        diff_prev = abs(t_hist - t_target_prev)
        if diff_prev < min_diff_prev:
            min_diff_prev = diff_prev
            best_prev = pos

    # If best_prev is None or frame 0 (meaning no frame exists prior to best_prev)
    if best_prev is None or best_prev == 0:
        return None

    # 2. Find best_preprev strictly prior to best_prev (guaranteeing preprev < prev)
    best_preprev = None
    min_diff_preprev = float("inf")
    for pos in range(best_prev):
        _, t_hist = history[pos]
        diff_preprev = abs(t_hist - t_target_preprev)
        if diff_preprev < min_diff_preprev:
            min_diff_preprev = diff_preprev
            best_preprev = pos

    if best_preprev is None:
        return None

    # 3. Check temporal vicinity tolerance
    if min_diff_prev > tolerance or min_diff_preprev > 2.0 * tolerance:
        return None

    return best_preprev, best_prev


def run_offline_inference(
    video_path: str,
    output_csv: Optional[str] = None,
    timestamp_csv: Optional[str] = None,
    model_path: Optional[str] = None,
    device: str = "cpu",
    conf_threshold: int = 100,
    stride_mode: str = "dynamic",
    detector_version: Optional[str] = None,
    warmup_status: str = "insufficient_frames",
    save_vis: Optional[str] = None,
    max_frames: Optional[int] = None,
    force_grayscale: bool = False,
    detector_engine: str = "tracknet"
) -> Dict[str, Any]:
    """
    Execute offline frame-by-frame inference on video.
    """
    vid_file = Path(video_path)
    if not vid_file.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # Determine output CSV path
    if output_csv is None:
        output_csv = str(vid_file.parent / f"{vid_file.stem}_detections.csv")
    out_csv_path = Path(output_csv)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Determine timestamp CSV
    ts_mapping = {}
    if timestamp_csv:
        ts_mapping = load_timestamp_csv(Path(timestamp_csv))
    else:
        # Attempt to auto-locate paired CSV (e.g., <name>_timestamps.csv or <trial_id>_timestamps.csv)
        auto_ts_csv = vid_file.parent / f"{vid_file.stem}_timestamps.csv"
        if auto_ts_csv.exists():
            logger.info(f"Auto-detected paired timestamp CSV: {auto_ts_csv}")
            ts_mapping = load_timestamp_csv(auto_ts_csv)

    # Open video capture
    cap = cv2.VideoCapture(str(vid_file))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {video_path}")

    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    logger.info(f"Opened video: {video_path} ({width}x{height} @ {fps:.2f} fps, {total_video_frames} frames)")

    # Initialize detector engine (TrackNet or MonoBallTracker fallback)
    if detector_engine == "mono":
        detector = None
        mono_tracker = MonoBallTracker()
        if not detector_version:
            detector_version = "MonoBallTracker_v2"
        logger.info(f"Detector initialized: version='{detector_version}', engine='mono'")
    else:
        mono_tracker = None
        detector = TrackNetDetector(model_path=model_path, device=device, force_grayscale=force_grayscale)

        # Resolve detector version string
        if not detector_version:
            if detector.use_onnx:
                detector_version = "TrackNetV2_ONNX"
            else:
                detector_version = "TrackNetV2_PT"

        logger.info(
            f"Detector initialized: version='{detector_version}', use_onnx={detector.use_onnx}, "
            f"device='{device}', force_grayscale={force_grayscale}"
        )

    # Optional video visualizer setup
    vis_writer = None
    if save_vis:
        vis_path = Path(save_vis)
        vis_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        vis_writer = cv2.VideoWriter(str(vis_path), fourcc, fps, (width, height))
        logger.info(f"Visualizer enabled: writing overlay video to {save_vis}")

    # Buffer for past frames: capacity 64 frames (covers up to 240+ fps within 66.6ms window)
    history_buffer = deque(maxlen=64)
    trail_points = deque(maxlen=16)
    prev_t_sec: Optional[float] = None

    records = []
    frame_idx = 0

    # Parse stride settings
    fixed_stride = 1
    if stride_mode.startswith("fixed:"):
        try:
            fixed_stride = max(1, int(stride_mode.split(":")[1]))
        except ValueError:
            fixed_stride = 1
    elif stride_mode.isdigit():
        fixed_stride = max(1, int(stride_mode))

    try:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break

            ret, frame = cap.read()
            if not ret or frame is None:
                # End of video stream reached
                break

            # 1. Determine physical timestamp t
            if frame_idx in ts_mapping:
                t_sec = float(ts_mapping[frame_idx])
            else:
                t_sec = float(frame_idx / fps)

            # 2. Check frame validity
            if frame.size == 0 or frame.shape[0] != height or frame.shape[1] != width:
                # Invalid / corrupted frame
                status = "invalid_frame"
                u_str, v_str = "", ""
                conf_val = 0
                records.append({
                    "frame": frame_idx,
                    "t": f"{t_sec:.6f}",
                    "u": u_str,
                    "v": v_str,
                    "conf": conf_val,
                    "status": status,
                    "detector_version": detector_version
                })
                frame_idx += 1
                continue

            # Store current frame in history buffer
            history_buffer.append((frame_idx, t_sec, frame))

            if mono_tracker is not None:
                dt = (t_sec - prev_t_sec) if prev_t_sec is not None else (1.0 / fps)
                dt = float(np.clip(dt, 1.0 / 300.0, 0.2))
                prev_t_sec = t_sec
                mx, my, _, mstate, _ = mono_tracker.process_frame(frame, dt=dt)
                if mstate == "WARMUP":
                    status = warmup_status
                    u_str, v_str = "", ""
                    conf_val = 0
                    ball_pt = None
                elif mstate == "LOCKED" and mx is not None and my is not None:
                    status = "detected"
                    u_val = float(mx)
                    v_val = float(my)
                    u_str = f"{u_val:.2f}"
                    v_str = f"{v_val:.2f}"
                    conf_val = 255
                    ball_pt = (int(round(u_val)), int(round(v_val)))
                else:
                    # COAST (Kalman extrapolation) and SEARCHING are not raw visual detections
                    status = "missed"
                    u_str, v_str = "", ""
                    conf_val = 0
                    ball_pt = None
            else:
                # 3. Determine 3 frames for TrackNet inference based on stride_mode
                frame_preprev = None
                frame_prev = None
                is_insufficient = False

                if stride_mode == "dynamic":
                    # Look up dynamically based on timestamps
                    hist_tuples = [(item[0], item[1]) for item in history_buffer]
                    indices = find_dynamic_stride_indices(hist_tuples, target_dt_33=1.0 / 30.0)
                    if indices is None:
                        is_insufficient = True
                    else:
                        pos_preprev, pos_prev = indices
                        frame_preprev = history_buffer[pos_preprev][2]
                        frame_prev = history_buffer[pos_prev][2]
                else:
                    # Fixed stride mode (e.g. 1, 2, 4)
                    req_offset_1 = fixed_stride
                    req_offset_2 = 2 * fixed_stride
                    if len(history_buffer) <= req_offset_2:
                        is_insufficient = True
                    else:
                        frame_prev = history_buffer[-1 - req_offset_1][2]
                        frame_preprev = history_buffer[-1 - req_offset_2][2]

                # 4. Perform TrackNet inference or record insufficient frames
                if is_insufficient:
                    status = warmup_status  # canonical 'insufficient_frames'
                    u_str, v_str = "", ""
                    conf_val = 0
                    ball_pt = None
                else:
                    # We have 3 frames: frame_preprev, frame_prev, current frame
                    curr_frame = frame
                    x_pred, y_pred, conf = detector.process_3_frames(
                        frame_preprev, frame_prev, curr_frame,
                        orig_size=(width, height)
                    )

                    conf_val = int(conf)
                    if x_pred is not None and y_pred is not None and conf_val >= conf_threshold:
                        status = "detected"
                        u_val = float(x_pred)
                        v_val = float(y_pred)
                        u_str = f"{u_val:.2f}"
                        v_str = f"{v_val:.2f}"
                        ball_pt = (int(round(u_val)), int(round(v_val)))
                    else:
                        status = "missed"
                        u_str = ""
                        v_str = ""
                        ball_pt = None

            # 5. Save structured record
            records.append({
                "frame": frame_idx,
                "t": f"{t_sec:.6f}",
                "u": u_str,
                "v": v_str,
                "conf": conf_val,
                "status": status,
                "detector_version": detector_version
            })

            # 6. Optional visualization output
            if vis_writer is not None:
                vis_frame = frame.copy()
                if status == "detected" and ball_pt is not None:
                    trail_points.append(ball_pt)
                    cv2.circle(vis_frame, ball_pt, 7, (0, 255, 255), -1)
                    cv2.circle(vis_frame, ball_pt, 10, (0, 0, 255), 2)
                    label = f"Ball: ({ball_pt[0]}, {ball_pt[1]}) conf={conf_val}"
                    cv2.putText(vis_frame, label, (ball_pt[0] + 12, ball_pt[1] - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                else:
                    trail_points.append(None)

                # Draw trajectory trail
                pts_list = [p for p in trail_points if p is not None]
                for p_i in range(1, len(pts_list)):
                    cv2.line(vis_frame, pts_list[p_i - 1], pts_list[p_i], (0, 165, 255), 2)

                # Overlay status HUD
                hud_color = (0, 255, 0) if status == "detected" else (
                    (0, 140, 255) if status == "missed" else (160, 160, 160)
                )
                hud_line1 = f"Frame: {frame_idx:04d} | t: {t_sec:.4f}s | Status: {status.upper()}"
                hud_line2 = f"Detector: {detector_version} | Conf: {conf_val} | Stride: {stride_mode}"
                cv2.putText(vis_frame, hud_line1, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, hud_color, 2)
                cv2.putText(vis_frame, hud_line2, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)

                vis_writer.write(vis_frame)

            frame_idx += 1

    finally:
        cap.release()
        if vis_writer is not None:
            vis_writer.release()

    # 7. Write strictly formatted CSV
    fieldnames = ["frame", "t", "u", "v", "conf", "status", "detector_version"]
    with open(out_csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow(row)

    logger.info(f"Inference CSV saved to {out_csv_path} ({len(records)} rows written)")

    # Summary statistics
    detected_count = sum(1 for r in records if r["status"] == "detected")
    missed_count = sum(1 for r in records if r["status"] == "missed")
    insufficient_count = sum(1 for r in records if r["status"] in ("insufficient_frames", "warmup"))
    invalid_count = sum(1 for r in records if r["status"] == "invalid_frame")

    logger.info(
        f"Inference Summary: total={len(records)}, detected={detected_count}, "
        f"missed={missed_count}, insufficient={insufficient_count}, invalid={invalid_count}"
    )

    return {
        "output_csv": str(out_csv_path),
        "total_frames": len(records),
        "detected_frames": detected_count,
        "missed_frames": missed_count,
        "insufficient_frames": insufficient_count,
        "invalid_frames": invalid_count,
        "detector_version": detector_version,
        "stride_mode": stride_mode,
        "records": records
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Standardized offline TrackNet inference tool with physical timestamp alignment."
    )
    parser.add_argument("video", help="Path to input video file.")
    parser.add_argument("--output-csv", default=None, help="Path for output CSV (default: <video>_detections.csv).")
    parser.add_argument("--timestamp-csv", default=None, help="Optional paired timestamp CSV from record_session.py.")
    parser.add_argument("--model-path", default=None, help="Path to TrackNet model (.onnx or .pt).")
    parser.add_argument("--device", default="cpu", help="Compute device ('cpu' or 'cuda').")
    parser.add_argument("--conf-threshold", type=int, default=100, help="Confidence threshold (0-255, default: 100).")
    parser.add_argument(
        "--stride", default="dynamic",
        help="Frame striding mode: 'dynamic' (33ms tracking), '1' (sequential), or 'fixed:N' (default: dynamic)."
    )
    parser.add_argument("--detector-version", default=None, help="Detector version identifier string.")
    parser.add_argument(
        "--warmup-status", default="insufficient_frames",
        choices=["insufficient_frames", "warmup"],
        help="Status label for initial frames lacking 3-frame history (default: insufficient_frames)."
    )
    parser.add_argument("--save-vis", default=None, help="Optional output path to save overlaid visualization video.")
    parser.add_argument("--max-frames", type=int, default=None, help="Limit maximum frames to process.")
    parser.add_argument("--force-grayscale", action="store_true", help="Force RGB/BGR frames to R=G=B gray before TrackNet.")
    parser.add_argument(
        "--detector-engine", default="tracknet", choices=["tracknet", "mono"],
        help="Detection engine: 'tracknet' (default) or 'mono' (MonoBallTracker v2 fallback)."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        run_offline_inference(
            video_path=args.video,
            output_csv=args.output_csv,
            timestamp_csv=args.timestamp_csv,
            model_path=args.model_path,
            device=args.device,
            conf_threshold=args.conf_threshold,
            stride_mode=args.stride,
            detector_version=args.detector_version,
            warmup_status=args.warmup_status,
            save_vis=args.save_vis,
            max_frames=args.max_frames,
            force_grayscale=args.force_grayscale,
            detector_engine=args.detector_engine
        )
    except Exception as e:
        logger.error(f"Inference failed with exception: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
