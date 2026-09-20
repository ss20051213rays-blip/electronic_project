"""实时演示流水线 (多线程 + 光流加速版)"""
import cv2
import argparse
import os
from pathlib import Path
import numpy as np
import time
import threading
import queue
import torch
from threading import Thread
import queue
from src.calibration_manager import CalibrationManager
from src.calibrate import calibrate_extrinsic
from src.tracknet_detector import TrackNetDetector

class VideoCaptureThreaded:
    """多线程视频读取流，让 CPU 专门负责无缝喂图"""
    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        self.q = queue.Queue(maxsize=3)
        self.stopped = False
        self.t = Thread(target=self.update, args=())
        self.t.daemon = True

    def start(self):
        if not self.cap.isOpened():
            return False
        self.t.start()
        return True

    def update(self):
        while not self.stopped:
            if not self.q.full():
                ret, frame = self.cap.read()
                if not ret:
                    self.stop()
                    return
                self.q.put((ret, frame))
            else:
                time.sleep(0.01)

    def read(self):
        if self.stopped and self.q.empty():
            return False, None
        return self.q.get()

    def stop(self):
        self.stopped = True
        self.cap.release()

def main():
    parser = argparse.ArgumentParser(description="Tennis Trajectory Demo")
    parser.add_argument("--video", type=str, default="", help="Path to video file. If empty, uses camera.")
    parser.add_argument("--device", type=int, default=0, help="Camera device index")
    parser.add_argument("--model", type=str, default="models/tracknet_full.pt", help="Path to ONNX/PT model")
    # W4 EdgePC Acceleration: Skip frames and use LK Optical Flow
    parser.add_argument("--skip-frames", type=int, default=2, help="Number of frames to skip TrackNet and use LK flow (EdgePC acceleration)")
    parser.add_argument("--max-fps", type=float, default=24.0, help="Maximum FPS limit (0 for unlimited)")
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

    # Load 2D Detector (TrackNet)
    device_to_use = 'cuda' if torch.cuda.is_available() else 'cpu'
    # Resolve model path relative to this script if it's the default relative path
    model_path = args.model
    if not os.path.isabs(model_path):
        model_path = str(Path(__file__).parent / model_path)
        
    print(f"Loading TrackNet Detector from {model_path} on {device_to_use}...")
    detector = TrackNetDetector(model_path=model_path, device=device_to_use)
    
    source = args.video if args.video else args.device
    cap = VideoCaptureThreaded(source)
    if not cap.start():
        print(f"Error: Cannot open source {source}")
        return

    print("\nStarting live demo (Multi-threaded + LK Optical Flow Pipeline).")
    print("Press 'q' to quit, 'r' to recalibrate extrinsics (hot update).")

    cv2.namedWindow("Tennis Trajectory Demo", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Tennis Trajectory Demo", 1280, 720)

    # LK Optical Flow params (Velocity-Compensated)
    lk_params = dict(winSize=(31, 31),
                     maxLevel=2,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    frame_count = 0
    last_loop_time = time.time()
    
    # --- ASYNC TRACKING SETUP ---
    task_queue = queue.Queue(maxsize=1)
    result_queue = queue.Queue(maxsize=1)
    
    def ai_worker():
        while True:
            task = task_queue.get()
            if task is None:
                break # Poison pill to exit
            idx, gray2, gray1, gray0, roi_center, orig_size = task
            start_ai = time.time()
            x, y, conf = detector.process_3_frames(gray2, gray1, gray0, roi_center=roi_center, orig_size=orig_size)
            ai_cost = (time.time() - start_ai) * 1000
            
            # Put result back (force overwrite if full to avoid stalling)
            while not result_queue.empty():
                try: result_queue.get_nowait()
                except: pass
            result_queue.put((idx, x, y, conf, ai_cost))
            
            # Thermal throttling cooldown for EdgePC (10ms)
            time.sleep(0.01)

    worker = threading.Thread(target=ai_worker, daemon=True)
    worker.start()
    
    # Time-Machine Buffer
    frame_history = {} # idx: {'gray': gray_img, 'rgb_resized': resized}
    current_ball_pos = None # Tracker state [[x, y]]
    ball_velocity = np.array([[[0.0, 0.0]]], dtype=np.float32) # Velocity compensation state
    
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
        
        frame_history[frame_count] = {'gray': gray, 'rgb_resized': rgb_resized}
        
        # Memory Leak Prevention: keep only last 60 frames
        if frame_count > 60:
            del frame_history[frame_count - 60]

        # 1. Async Result Processing (Time-Machine Catch-up)
        if not result_queue.empty():
            ai_idx, ai_x, ai_y, ai_conf, ai_cost = result_queue.get()
            roi_mode = "ROI 256x256" if current_ball_pos is not None else "Full 640x360"
            if frame_count % 15 <= 5: # Print occasionally
                print(f"[Profiler] AI Thread | Engine: CNN ({roi_mode}) | Cost: {ai_cost:.1f} ms | Drift corrected at frame {ai_idx}")
            
            if ai_conf > 180 and ai_x is not None and ai_y is not None:
                # Time-machine catch up
                temp_pos = np.array([[[float(ai_x), float(ai_y)]]], dtype=np.float32)
                temp_vel = np.array([[[0.0, 0.0]]], dtype=np.float32)
                
                catch_up_success = True
                for i in range(ai_idx, frame_count - 1):
                    if i not in frame_history or (i+1) not in frame_history:
                        continue
                    prev_g = frame_history[i]['gray']
                    curr_g = frame_history[i+1]['gray']
                    
                    next_pos_guess = temp_pos + temp_vel
                    p1, st, err = cv2.calcOpticalFlowPyrLK(
                        prev_g, curr_g, temp_pos, next_pos_guess, 
                        flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk_params
                    )
                    
                    if st[0][0] == 1:
                        temp_vel = p1 - temp_pos
                        temp_pos = p1
                    else:
                        # Coast blindly using velocity if LK fails (e.g. uniform background)
                        temp_pos = next_pos_guess
                        
                if catch_up_success:
                    current_ball_pos = temp_pos
                    ball_velocity = temp_vel
                else:
                    current_ball_pos = None
                    ball_velocity = np.array([[[0.0, 0.0]]], dtype=np.float32)
            else:
                current_ball_pos = None
                ball_velocity = np.array([[[0.0, 0.0]]], dtype=np.float32)

        # 2. Synchronous LK Tracking for current frame display
        x_draw, y_draw = None, None
        if current_ball_pos is not None and frame_count - 1 in frame_history:
            prev_gray = frame_history[frame_count - 1]['gray']
            
            next_pos_guess = current_ball_pos + ball_velocity
            p1, st, err = cv2.calcOpticalFlowPyrLK(
                prev_gray, gray, current_ball_pos, next_pos_guess, 
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk_params
            )
            
            if st[0][0] == 1:
                ball_velocity = p1 - current_ball_pos
                current_ball_pos = p1
            else:
                # Coast blindly using velocity
                current_ball_pos = next_pos_guess
                
            x_draw, y_draw = current_ball_pos.ravel()

        # 3. Feed the AI worker
        if frame_count >= 3:
            # Force clear the queue so the AI always gets the absolute freshest frame!
            while not task_queue.empty():
                try: task_queue.get_nowait()
                except: pass
                
            roi_center = (float(current_ball_pos[0][0][0]), float(current_ball_pos[0][0][1])) if current_ball_pos is not None else None
            # Extract 3 frames from history
            try:
                g2 = frame_history[frame_count-2]['rgb_resized']
                g1 = frame_history[frame_count-1]['rgb_resized']
                g0 = frame_history[frame_count]['rgb_resized']
                task_queue.put((frame_count, g2, g1, g0, roi_center, orig_size))
            except KeyError:
                pass
                
        # 4. Draw Detection
        if x_draw is not None and y_draw is not None:
            cv2.circle(frame, (int(x_draw), int(y_draw)), 10, (0, 255, 0), -1)
            cv2.putText(frame, "LK Sync", (int(x_draw)+15, int(y_draw)-15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        
        # 5. FPS Limiter & Display
        elapsed_total = time.time() - start_time
        if args.max_fps > 0:
            target_delay = 1.0 / args.max_fps
            wait_time = max(1, int((target_delay - elapsed_total) * 1000))
        else:
            wait_time = 1  # Uncapped framerate
            
        # Calculate true FPS encompassing the wait time from the previous loop
        current_time = time.time()
        actual_fps = 1.0 / (current_time - last_loop_time + 1e-5)
        last_loop_time = current_time
        
        status_text = f"3D VALID (Session: {session_id}) | FPS: {actual_fps:.1f}" if is_3d_ready else f"2D ONLY (Press 'r' to calibrate) | FPS: {actual_fps:.1f}"
        color = (0, 255, 0) if is_3d_ready else (0, 0, 255)
        
        cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("Tennis Trajectory Demo", frame)
        
        key = cv2.waitKey(wait_time) & 0xFF

        if key == ord('q'):
            task_queue.put(None)
            break
        elif key == ord('r'):
            print("\\n--- Hot Recalibration Triggered ---")
            temp_img = "data/temp_calib_frame.jpg"
            cv2.imwrite(temp_img, frame)
            
            calibrate_extrinsic(temp_img)
            rvec, tvec, session_id = manager.load_extrinsic()
            if rvec is not None:
                print(f"Hot update successful. New Session: {session_id}")
                is_3d_ready = True
            else:
                print("Hot update failed. Falling back to 2D only.")
                is_3d_ready = False

    cap.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
