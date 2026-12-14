#!/usr/bin/env python3
"""
scripts/record_session.py

阶段二核心数据链录制工具：
1. 基于统一 CameraCapture 类进行取流；
2. 时间戳优先读取底层驱动/硬件时间戳 (cv2.CAP_PROP_POS_MSEC)，若驱动不可用则统一使用系统单调时钟 time.monotonic_ns()；
3. 保存原始全帧率视频 (*.mp4)；
4. 保存逐帧时间戳 CSV (frame, t, hw_t_ms, sys_t_ns, dt_ms)；
5. 保存完整元数据 JSON (相机型号、分辨率、标称/实测帧率、曝光档位、外参 session_id、场地 layout_id、光照条件、采集编号 trial_id 等)；
6. 硬件参数锁定与探测：读取并尝试锁定曝光、对焦、白平衡为固定值；若底层硬件/操作系统不支持，明确写入元数据，杜绝假定成功。
"""

import os
import sys
import time
import json
import csv
import argparse
import datetime
import logging
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

# Robust import resolution for project modules
script_path = Path(__file__).resolve()
project_root = script_path.parent.parent  # EE318_Tennis_Trajectory
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import cv2
import numpy as np
from src.capture import CameraCapture, probe_and_lock_camera_hardware

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("record_session")


def record_session(
    source: Any = 0,
    width: int = 1280,
    height: int = 720,
    fps: float = 30.0,
    duration: Optional[float] = None,
    max_frames: Optional[int] = None,
    output_dir: str = "data/recordings",
    trial_id: Optional[str] = None,
    session_id: str = "session_default",
    layout_id: str = "field_layout_standard",
    lighting_condition: str = "indoor_standard",
    camera_model: str = "Generic_USB_Camera",
    lock_exposure: Optional[float] = None,
    lock_focus: Optional[float] = None,
    lock_white_balance: Optional[float] = None,
    show_preview: bool = True,
    fourcc: str = "mp4v"
) -> Dict[str, Any]:
    """
    Core recording session function.
    Captures video, logs timestamps to CSV, probes/locks camera hardware,
    and writes comprehensive metadata JSON.
    """
    # 1. Generate unique trial_id if not specified
    if not trial_id:
        timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        trial_id = f"trial_{timestamp_str}"

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    video_filename = f"{trial_id}.mp4"
    csv_filename = f"{trial_id}_timestamps.csv"
    meta_filename = f"{trial_id}_metadata.json"

    video_path = out_dir / video_filename
    csv_path = out_dir / csv_filename
    meta_path = out_dir / meta_filename

    logger.info(f"Starting recording session '{trial_id}' for source {source}")
    logger.info(f"Target format: {width}x{height} @ {fps} fps")

    # 2. Initialize CameraCapture
    cap = CameraCapture(
        source=source,
        width=width,
        height=height,
        target_fps=int(fps),
        buffer_size=10,
        drop_on_overflow=False
    )

    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source}")

    # 3. Hardware parameter probing and locking
    hardware_probe = cap.lock_hardware_parameters(
        exposure=lock_exposure,
        focus=lock_focus,
        white_balance=lock_white_balance
    )
    logger.info(f"Hardware parameters probe/lock result: {hardware_probe}")

    actual_w = int(cap.actual_width)
    actual_h = int(cap.actual_height)
    actual_fps = float(cap.actual_fps) if cap.actual_fps and cap.actual_fps > 0 else float(fps)

    # 4. Initialize VideoWriter
    fourcc_code = cv2.VideoWriter_fourcc(*fourcc)
    writer = cv2.VideoWriter(str(video_path), fourcc_code, actual_fps, (actual_w, actual_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open VideoWriter for {video_path}")

    # 5. Start background capture thread
    if not cap.start():
        cap.release()
        writer.release()
        raise RuntimeError("Failed to start CameraCapture background thread")

    timestamp_rows = []
    start_wall_time = time.time()
    frame_idx = 0

    hw_t0_ms = None
    sys_t0_ns = None
    prev_t_sec = 0.0
    hw_ts_valid = False

    logger.info("Recording in progress... Press 'q' in preview window to stop.")

    try:
        while True:
            # Check duration limits
            if duration is not None and (time.time() - start_wall_time) >= duration:
                logger.info(f"Duration limit of {duration}s reached. Stopping capture.")
                break

            if max_frames is not None and frame_idx >= max_frames:
                logger.info(f"Max frames limit of {max_frames} reached. Stopping capture.")
                break

            ret, frame, sys_t_ns, hw_t_ms = cap.read_frame_with_hw_ts(timeout=1.0)
            if not ret or frame is None:
                logger.info("Stream ended or no frame received. Exiting loop.")
                break

            if sys_t0_ns is None:
                sys_t0_ns = sys_t_ns

            # Hardware timestamp validity check: must be >= 0 and monotonically positive
            if hw_t_ms is not None and hw_t_ms >= 0:
                if hw_t0_ms is None:
                    hw_t0_ms = hw_t_ms
                if hw_t_ms > hw_t0_ms:
                    hw_ts_valid = True

            # Determine primary physical timestamp t (in seconds)
            if hw_ts_valid and hw_t_ms is not None and hw_t0_ms is not None:
                t_sec = (hw_t_ms - hw_t0_ms) / 1000.0
            else:
                t_sec = (sys_t_ns - sys_t0_ns) / 1e9

            # Calculate dt_ms
            if frame_idx == 0:
                dt_ms = 0.0
            else:
                dt_ms = (t_sec - prev_t_sec) * 1000.0
            prev_t_sec = t_sec

            # Record row: frame, t, hw_t_ms, sys_t_ns, dt_ms
            hw_val_recorded = float(hw_t_ms) if hw_t_ms is not None else -1.0
            timestamp_rows.append({
                "frame": frame_idx,
                "t": round(float(t_sec), 6),
                "hw_t_ms": round(hw_val_recorded, 3),
                "sys_t_ns": int(sys_t_ns),
                "dt_ms": round(float(dt_ms), 3)
            })

            # Write frame to video
            writer.write(frame)
            frame_idx += 1

            # Optional GUI preview
            if show_preview:
                display_frame = frame.copy()
                fps_curr = cap.get_fps_stats()
                info_text = f"Trial: {trial_id} | Frame: {frame_idx} | FPS: {fps_curr:.1f} | Drops: {cap.dropped_frames}"
                cv2.putText(display_frame, info_text, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Record Session Preview (Press 'q' to stop)", display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("User requested stop via 'q' key.")
                    break

    finally:
        cap.stop()
        writer.release()
        if show_preview:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    total_wall_duration = time.time() - start_wall_time
    capture_stats = cap.get_stats()
    measured_fps = frame_idx / total_wall_duration if total_wall_duration > 0 else 0.0

    # 6. Write Timestamp CSV with strict newline endings
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        fieldnames = ["frame", "t", "hw_t_ms", "sys_t_ns", "dt_ms"]
        csv_writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        csv_writer.writeheader()
        for row in timestamp_rows:
            csv_writer.writerow(row)
    logger.info(f"Timestamp CSV saved to {csv_path} ({len(timestamp_rows)} rows)")

    # 7. Write Comprehensive Metadata JSON
    metadata = {
        "trial_id": trial_id,
        "record_time_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "camera_model": camera_model,
        "resolution": [actual_w, actual_h],
        "nominal_fps": float(fps),
        "measured_fps": round(measured_fps, 3),
        "exposure_setting": lock_exposure,
        "session_id": session_id,
        "layout_id": layout_id,
        "lighting_condition": lighting_condition,
        "camera": {
            "model": camera_model,
            "source": str(source),
            "backend": "cv2.VideoCapture",
            "resolution": [actual_w, actual_h],
            "nominal_fps": float(fps),
            "measured_fps": round(measured_fps, 3)
        },
        "environment": {
            "session_id": session_id,
            "layout_id": layout_id,
            "lighting_condition": lighting_condition
        },
        "hardware_parameters": hardware_probe,
        "hardware_parameter_summary": {
            "all_locked": bool(hardware_probe.get("exposure", {}).get("locked") and
                               hardware_probe.get("focus", {}).get("locked") and
                               hardware_probe.get("white_balance", {}).get("locked")),
            "exposure_locked": bool(hardware_probe.get("exposure", {}).get("locked")),
            "focus_locked": bool(hardware_probe.get("focus", {}).get("locked")),
            "white_balance_locked": bool(hardware_probe.get("white_balance", {}).get("locked"))
        },
        "timestamp_strategy": {
            "primary_source": "hw_timestamp" if hw_ts_valid else "sys_monotonic_ns",
            "hw_timestamp_available": hw_ts_valid
        },
        "capture_stats": {
            "total_frames": frame_idx,
            "dropped_frames": capture_stats["dropped_frames"],
            "drop_rate": round(capture_stats["drop_rate"], 6),
            "duration_s": round(total_wall_duration, 4),
            "effective_fps": round(measured_fps, 3)
        },
        "files": {
            "video_path": str(video_path),
            "timestamp_csv_path": str(csv_path),
            "metadata_json_path": str(meta_path)
        }
    }

    with open(meta_path, mode="w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    logger.info(f"Metadata JSON saved to {meta_path}")

    return {
        "trial_id": trial_id,
        "total_frames": frame_idx,
        "measured_fps": measured_fps,
        "video_path": str(video_path),
        "timestamp_csv_path": str(csv_path),
        "metadata_json_path": str(meta_path),
        "metadata": metadata
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified video session recording tool with hardware probing and timestamp tracing."
    )
    parser.add_argument("--source", default="0", help="Camera device index (e.g. 0) or input video file path.")
    parser.add_argument("--width", type=int, default=1280, help="Target width (default: 1280).")
    parser.add_argument("--height", type=int, default=720, help="Target height (default: 720).")
    parser.add_argument("--fps", type=float, default=30.0, help="Target frame rate (default: 30.0).")
    parser.add_argument("--duration", type=float, default=None, help="Recording duration in seconds (optional).")
    parser.add_argument("--max-frames", type=int, default=None, help="Max frames to capture (optional).")
    parser.add_argument("--output-dir", default="data/recordings", help="Output directory (default: data/recordings).")
    parser.add_argument("--trial-id", default=None, help="Unique trial ID (default: trial_YYYYMMDD_HHMMSS).")
    parser.add_argument("--session-id", default="session_default", help="Extrinsic calibration session ID.")
    parser.add_argument("--layout-id", default="field_layout_standard", help="Court layout configuration ID.")
    parser.add_argument("--lighting", default="indoor_standard", help="Lighting condition description.")
    parser.add_argument("--camera-model", default="Generic_USB_Camera", help="Camera model name.")
    parser.add_argument("--lock-exposure", type=float, default=None, help="Lock exposure value if supported.")
    parser.add_argument("--lock-focus", type=float, default=None, help="Lock focus value if supported.")
    parser.add_argument("--lock-wb", type=float, default=None, help="Lock white balance temperature if supported.")
    parser.add_argument("--no-preview", action="store_true", help="Run in headless mode without cv2 preview window.")
    parser.add_argument("--fourcc", default="mp4v", help="Video codec FourCC (default: mp4v).")
    return parser.parse_args()


def main():
    args = parse_args()

    # Convert source to int if numeric
    source = int(args.source) if args.source.isdigit() else args.source

    try:
        result = record_session(
            source=source,
            width=args.width,
            height=args.height,
            fps=args.fps,
            duration=args.duration,
            max_frames=args.max_frames,
            output_dir=args.output_dir,
            trial_id=args.trial_id,
            session_id=args.session_id,
            layout_id=args.layout_id,
            lighting_condition=args.lighting,
            camera_model=args.camera_model,
            lock_exposure=args.lock_exposure,
            lock_focus=args.lock_focus,
            lock_white_balance=args.lock_wb,
            show_preview=not args.no_preview,
            fourcc=args.fourcc
        )
        print("\n" + "=" * 60)
        print("Recording Completed Successfully!")
        print(f"Trial ID:    {result['trial_id']}")
        print(f"Total Frames:{result['total_frames']}")
        print(f"Measured FPS:{result['measured_fps']:.2f}")
        print(f"Video File:  {result['video_path']}")
        print(f"CSV File:    {result['timestamp_csv_path']}")
        print(f"Meta File:   {result['metadata_json_path']}")
        print("=" * 60)
    except Exception as e:
        logger.error(f"Recording failed with exception: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
