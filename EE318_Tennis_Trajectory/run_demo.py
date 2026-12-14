"""实时演示流水线 (多线程 + 光流加速版)"""
import cv2
import argparse
import os
from pathlib import Path
import numpy as np
import time
import threading
import queue
from collections import deque

try:
    import torch
    has_torch = True
except ImportError:
    torch = None
    has_torch = False

from src.calibration_manager import CalibrationManager
from src.calibrate import calibrate_extrinsic
from src.capture import CameraCapture
from src.tracknet_detector import TrackNetDetector


def main():
    parser = argparse.ArgumentParser(description="Tennis Trajectory Demo")
    parser.add_argument("--video", type=str, default="", help="Path to video file. If empty, uses camera.")
    parser.add_argument("--device", type=int, default=0, help="Camera device index")
    
    # Model defaults: prefer onnx if present, otherwise pt
    candidate_onnx = Path(__file__).parent / "models" / "tracknet_full.onnx"
    default_model = "models/tracknet_full.onnx" if candidate_onnx.exists() else "models/tracknet_full.pt"
    parser.add_argument("--model", type=str, default=default_model, help="Path to ONNX/PT model")
    parser.add_argument("--max-fps", type=float, default=24.0, help="Maximum FPS limit (0 for unlimited)")
    parser.add_argument("--max-frames", type=int, default=0, help="Exit after N frames (0 for unlimited, useful for testing)")
    parser.add_argument("--headless", action="store_true", help="Run without cv2.imshow for automated testing")
    args = parser.parse_args()

    manager = CalibrationManager(config_dir="config")
    
    # Pre-check calibration
    print("Performing Calibration Pre-check...")
    rvec, tvec, session_id = manager.load_extrinsic()
    
    is_3d_ready = False
    if rvec is not None and tvec is not None:
        print(f"Loaded existing extrinsic session: {session_id}")
        is_3d_ready = True
    else:
        print("Warning: No valid extrinsic calibration found. Running in 2D only mode.")

    # Select device
    if has_torch and torch.cuda.is_available():
        device_to_use = 'cuda'
    else:
        device_to_use = 'cpu'

    model_path = args.model
    if not os.path.isabs(model_path):
        model_path = str(Path(__file__).parent / model_path)
        
    print(f"Loading TrackNet Detector from {model_path} on {device_to_use}...")
    detector = TrackNetDetector(model_path=model_path, device=device_to_use)
    
    source = args.video if args.video else args.device
    if args.video:
        candidate_paths = [
            Path(args.video),
            Path(__file__).parent / args.video,
            Path(__file__).parent / "data" / "raw_videos" / args.video,
            Path(__file__).parent / "data" / "test_clips" / args.video,
            Path(__file__).parent / "data" / args.video,
        ]
        for p in candidate_paths:
            if p.is_file():
                source = str(p)
                break

    # Unified threaded capture backend
    cap = CameraCapture(source=source)
    if not cap.start():
        print(f"Error: Cannot open source {source}")
        return

    print("\nStarting live demo (Multi-threaded + LK Optical Flow Pipeline).")
    print("Press 'q' to quit, 'r' to recalibrate extrinsics (hot update).")

    if not args.headless:
        cv2.namedWindow("Tennis Trajectory Demo", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Tennis Trajectory Demo", 1280, 720)

    # LK Optical Flow params
    lk_params = dict(winSize=(31, 31),
                     maxLevel=2,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    frame_count = 0
    last_loop_time = time.time()
    
    # --- ASYNC TRACKING SETUP ---
    task_queue = queue.Queue(maxsize=1)
    result_queue = queue.Queue(maxsize=1)
    ai_busy = threading.Event()

    def ai_worker():
        while True:
            task = task_queue.get()
            if task is None:
                break  # Poison pill to exit
            ai_busy.set()
            idx, f2, f1, f0, orig_size = task
            start_ai = time.time()
            x, y, conf = detector.process_3_frames(f2, f1, f0, roi_center=None, orig_size=orig_size)
            ai_cost = (time.time() - start_ai) * 1000
            
            # Force overwrite old result
            while not result_queue.empty():
                try:
                    result_queue.get_nowait()
                except queue.Empty:
                    break
            result_queue.put((idx, x, y, conf, ai_cost))
            ai_busy.clear()

    worker = threading.Thread(target=ai_worker, daemon=True)
    worker.start()
    
    # Tracking state
    prev_gray = None
    current_ball_pos = None   # np.array [[[x, y]]] in original resolution
    lk_coast_count = 0        # How many consecutive frames LK has failed
    MAX_LK_COAST = 3          # Max frames to coast before giving up
    ai_last_frame_idx = 0     # Frame index of the last AI result we consumed
    frame_buf = deque(maxlen=3)  # Standard 3-frame buffer container

    try:
        while True:
            start_time = time.time()
            ret, frame = cap.read()
            if not ret or frame is None:
                print("End of video stream.")
                break

            frame_count += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rgb_resized = cv2.resize(frame, (640, 360))
            orig_size = (frame.shape[1], frame.shape[0])

            # 1. Check for AI result
            if not result_queue.empty():
                ai_idx, ai_x, ai_y, ai_conf, ai_cost = result_queue.get()

                if frame_count % 10 == 0:
                    print(f"[Profiler] AI cost: {ai_cost:.0f}ms | conf: {ai_conf} | frame gap: {frame_count - ai_idx}")
                
                if ai_conf > 100 and ai_x is not None and ai_y is not None:
                    # Directly use AI result as ground truth position
                    current_ball_pos = np.array([[[float(ai_x), float(ai_y)]]], dtype=np.float32)
                    lk_coast_count = 0
                    ai_last_frame_idx = ai_idx
                else:
                    # AI says no ball found - reset tracking
                    current_ball_pos = None
                    lk_coast_count = 0

            # 2. LK Optical Flow tracking for the current frame
            x_draw, y_draw = None, None
            if current_ball_pos is not None and prev_gray is not None:
                p1, st, err = cv2.calcOpticalFlowPyrLK(
                    prev_gray, gray, current_ball_pos, None, **lk_params
                )
                
                if st is not None and st[0][0] == 1:
                    current_ball_pos = p1
                    lk_coast_count = 0
                    x_draw, y_draw = p1.ravel()
                else:
                    # LK failed - increment coast counter
                    lk_coast_count += 1
                    if lk_coast_count > MAX_LK_COAST:
                        # Lost tracking, reset and wait for AI
                        current_ball_pos = None
                        lk_coast_count = 0
                    else:
                        # Keep old position for a few frames
                        x_draw, y_draw = current_ball_pos.ravel()

            # 3. Build 3-frame buffer and feed AI worker when idle
            frame_buf.append(rgb_resized)
            if len(frame_buf) == 3 and not ai_busy.is_set():
                while not task_queue.empty():
                    try:
                        task_queue.get_nowait()
                    except queue.Empty:
                        break
                try:
                    task_queue.put_nowait((frame_count, frame_buf[0], frame_buf[1], frame_buf[2], orig_size))
                except (queue.Full, IndexError):
                    pass
                             
            # 4. Draw Detection
            if x_draw is not None and y_draw is not None:
                ix, iy = int(x_draw), int(y_draw)
                h, w = frame.shape[:2]
                if 0 <= ix < w and 0 <= iy < h:
                    cv2.circle(frame, (ix, iy), 10, (0, 255, 0), -1)
                    cv2.putText(frame, "Ball", (ix+15, iy-15), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                             
            # 5. FPS Limiter & Display
            elapsed_total = time.time() - start_time
            if args.max_fps > 0:
                target_delay = 1.0 / args.max_fps
                wait_time = max(1, int((target_delay - elapsed_total) * 1000))
            else:
                wait_time = 1
                
            current_time = time.time()
            actual_fps = 1.0 / (current_time - last_loop_time + 1e-5)
            last_loop_time = current_time
            
            status_text = f"3D VALID (Session: {session_id}) | FPS: {actual_fps:.1f}" if is_3d_ready else f"2D ONLY (Press 'r' to calibrate) | FPS: {actual_fps:.1f}"
            color = (0, 255, 0) if is_3d_ready else (0, 0, 255)
            
            if not args.headless:
                cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.imshow("Tennis Trajectory Demo", frame)
                key = cv2.waitKey(wait_time) & 0xFF
            else:
                key = 255

            if args.max_frames > 0 and frame_count >= args.max_frames:
                print(f"Reached max frames limit ({args.max_frames}), exiting via 'q'...")
                key = ord('q')

            prev_gray = gray

            if key == ord('q'):
                print("User pressed 'q', exiting cleanly...")
                break
            elif key == ord('r'):
                print("\n--- Hot Recalibration Triggered ---")
                temp_img = "data/temp_calib_frame.jpg"
                cv2.imwrite(temp_img, frame)
                
                success, rvec_new, tvec_new, new_sess = calibrate_extrinsic(temp_img)
                if success:
                    session_id = new_sess
                    print(f"Hot update successful. New Session: {session_id}")
                    is_3d_ready = True
                else:
                    print("Hot update failed. Falling back to 2D only.")
                    is_3d_ready = False
    finally:
        # Graceful worker shutdown: poison pill and thread join
        try:
            task_queue.put_nowait(None)
        except queue.Full:
            pass
        worker.join(timeout=2.0)
        cap.stop()
        if not args.headless:
            cv2.destroyAllWindows()
        print("Demo shutdown completed cleanly.")


if __name__ == "__main__":
    main()
