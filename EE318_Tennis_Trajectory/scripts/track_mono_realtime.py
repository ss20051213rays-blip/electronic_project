#!/usr/bin/env python3
"""
Real-Time Monochrome High-Speed Tennis Ball Tracker CLI (1280x720).

Uses EE318_Tennis_Trajectory/src/mono_tracker.py (MonoBallTracker).
When recording ('r'), saves both the video (at measured EMA FPS) and a paired
per-frame nanosecond monotonic timestamp CSV (`<clip>_timestamps.csv`).
For formal 60-second benchmark or research recordings, prefer `scripts/record_session.py`.

Controls:
  b       : Reset background model (press after moving the camera)
  m       : Toggle foreground mask debug overlay
  c       : Clear trajectory trails
  r       : Start / Stop recording a raw clip + timestamp CSV to data/test_clips/
  q / ESC : Quit
"""

import argparse
import csv
import sys
import time
from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.mono_tracker import MonoBallTracker, ParabolicKalman2D, detect_ball_candidates  # noqa: E402,F401


def main():
    parser = argparse.ArgumentParser(description="Real-time Monochrome High-Speed Tennis Ball Tracker (v2)")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0 for LRCP V720P)")
    parser.add_argument("--width", type=int, default=1280, help="Frame width")
    parser.add_argument("--height", type=int, default=720, help="Frame height")
    parser.add_argument("--fps", type=int, default=120, help="Requested FPS")
    parser.add_argument("--var_threshold", type=float, default=26.0, help="MOG2 sensitivity")
    args = parser.parse_args()

    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        print(f"Error: Failed to open camera {args.camera}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    afps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Camera {args.camera} opened (driver reported): {aw}x{ah} @ {afps:.1f} FPS")
    print("Controls: [b] Reset BG | [m] Toggle Mask | [c] Clear Trail | [r] Record Clip+Timestamps | [q/ESC] Quit")

    tracker = MonoBallTracker(var_threshold=args.var_threshold)
    show_mask = False
    recording = False
    writer = None
    ts_file = None
    ts_writer = None
    rec_start_ns = 0
    rec_prev_ns = 0
    rec_frame_idx = 0
    rec_path = None
    clips_dir = PROJECT_ROOT / "data" / "test_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    win_name = f"Mono High-Speed Tennis Tracker v2 ({aw}x{ah}) - Q to quit"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, min(aw, 1280), min(ah, 720))

    prev_t = time.time()
    fps_ema = 0.0
    proc_ema = 0.0

    try:
        while True:
            t0 = time.time()
            sys_ns = time.monotonic_ns()
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            dt = t0 - prev_t
            prev_t = t0
            if dt > 0:
                inst_fps = 1.0 / dt
                fps_ema = inst_fps if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst_fps

            if recording and writer is not None:
                writer.write(frame)
                if ts_writer is not None:
                    t_sec = (sys_ns - rec_start_ns) / 1e9
                    dt_ms = (sys_ns - rec_prev_ns) / 1e6 if rec_frame_idx > 0 else 0.0
                    hw_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                    ts_writer.writerow([rec_frame_idx, f"{t_sec:.6f}", f"{hw_ms:.3f}", sys_ns, f"{dt_ms:.3f}"])
                    rec_prev_ns = sys_ns
                    rec_frame_idx += 1

            t_algo_start = time.time()
            x, y, radius, state, fg = tracker.process_frame(frame, dt=dt)
            proc_ms = (time.time() - t_algo_start) * 1000.0
            proc_ema = proc_ms if proc_ema == 0 else 0.9 * proc_ema + 0.1 * proc_ms

            vis = frame.copy()
            if x is not None and y is not None:
                col = (0, 255, 0) if state == "LOCKED" else (0, 180, 255)
                cv2.circle(vis, (int(x), int(y)), max(8, int(radius)), col, 2, cv2.LINE_AA)
                cv2.drawMarker(vis, (int(x), int(y)), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)

            # Render completed trajectory segments faintly for history context
            for old_seg in tracker.segments:
                for i in range(1, len(old_seg)):
                    cv2.line(vis, old_seg[i - 1], old_seg[i], (100, 140, 100), 1, cv2.LINE_AA)

            # Render active trajectory segment brightly
            seg = tracker.current_segment
            for i in range(1, len(seg)):
                alpha = i / len(seg)
                thickness = max(1, int(4 * alpha))
                color = (0, int(255 * alpha), int(255 * (1.0 - alpha * 0.5)))
                cv2.line(vis, seg[i - 1], seg[i], color, thickness, cv2.LINE_AA)

            if show_mask:
                mask_small = cv2.resize(fg, (320, 180))
                mask_bgr = cv2.cvtColor(mask_small, cv2.COLOR_GRAY2BGR)
                vis[60:240, aw - 336 : aw - 16] = mask_bgr
                cv2.rectangle(vis, (aw - 336, 60), (aw - 16, 240), (0, 255, 255), 2)

            cv2.rectangle(vis, (0, 0), (aw, 48), (20, 20, 20), -1)
            state_col = (0, 255, 0) if state == "LOCKED" else ((0, 200, 255) if state == "COAST" else (180, 180, 180))
            rec_str = f"  |  [REC {rec_frame_idx}f]" if recording else ""
            cv2.putText(
                vis,
                f"Mono Tracker v2 | {state} | Loop FPS: {fps_ema:.1f} | Algo: {proc_ema:.1f}ms{rec_str}",
                (14, 31),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.70,
                state_col,
                2,
                cv2.LINE_AA,
            )
            cv2.rectangle(vis, (0, ah - 32), (aw, ah), (20, 20, 20), -1)
            cv2.putText(
                vis,
                "B: Reset BG | M: Mask View | C: Clear Trail | R: Record Clip+Timestamps | Q/ESC: Quit",
                (14, ah - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (210, 210, 210),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(win_name, vis)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break
            elif key == ord("b"):
                tracker.reset_background()
                print("Background model reset.")
            elif key == ord("m"):
                show_mask = not show_mask
            elif key == ord("c"):
                tracker.clear_trails()
            elif key == ord("r"):
                if not recording:
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    rec_path = clips_dir / f"mono_toss_{ts}.mp4"
                    ts_csv_path = clips_dir / f"mono_toss_{ts}_timestamps.csv"
                    write_fps = round(fps_ema, 1) if fps_ema >= 15.0 else float(args.fps)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(rec_path), fourcc, write_fps, (aw, ah))
                    ts_file = open(ts_csv_path, "w", newline="")
                    ts_writer = csv.writer(ts_file)
                    ts_writer.writerow(["frame", "t", "hw_t_ms", "sys_t_ns", "dt_ms"])
                    rec_start_ns = time.monotonic_ns()
                    rec_prev_ns = rec_start_ns
                    rec_frame_idx = 0
                    recording = True
                    print(f"Started recording to {rec_path} (header FPS={write_fps:.1f}) + {ts_csv_path.name}")
                else:
                    recording = False
                    if writer is not None:
                        writer.release()
                        writer = None
                    if ts_file is not None:
                        ts_file.close()
                        ts_file = None
                        ts_writer = None
                    print(f"Saved clip ({rec_frame_idx} frames): {rec_path}")
    finally:
        if writer is not None:
            writer.release()
        if ts_file is not None:
            ts_file.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
