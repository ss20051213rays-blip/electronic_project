"""实时演示流水线 (多线程 + 光流加速版)"""
import cv2
import argparse
import os
from pathlib import Path
import numpy as np
import time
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
    parser.add_argument("--output", type=str, default="", help="Path to save output video (e.g., result.mp4)")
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

    # Initialize VideoWriter if output is specified
    out_video = None
    if args.output:
        # Get frame size from the first frame
        ret, temp_frame = cap.read()
        if ret:
            h, w = temp_frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_video = cv2.VideoWriter(args.output, fourcc, 30.0, (w, h))
            # Put the frame back by restarting or simply re-initializing? 
            # VideoCaptureThreaded doesn't support seeking. So we just can't easily push it back.
            # We'll just read dimensions from it. The first frame will be skipped, which is fine for a demo.
        else:
            print("Failed to read first frame for VideoWriter.")

    # LK Optical Flow params
    lk_params = dict(winSize=(15, 15),
                     maxLevel=2,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    frame_count = 0
    prev_gray = None
    last_ball_pos = None # numpy array [[x, y]] for LK

    while True:
        start_time = time.time()
        ret, frame = cap.read()
        if not ret or frame is None:
            print("End of video stream.")
            break

        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        x_pred, y_pred, conf = None, None, 0
        use_lk = False

        # W4: EdgePC Acceleration - Optical Flow tracking between TrackNet frames
        if args.skip_frames > 0 and (frame_count % (args.skip_frames + 1) != 0):
            if last_ball_pos is not None and prev_gray is not None:
                # Use LK Optical Flow
                p1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, gray, last_ball_pos, None, **lk_params)
                if st[0][0] == 1: # Tracked successfully
                    x_pred, y_pred = p1.ravel()
                    use_lk = True
                    last_ball_pos = np.array([[[x_pred, y_pred]]], dtype=np.float32)
                else:
                    last_ball_pos = None
                    use_lk = True # Ball lost, but still skip CNN to maintain high FPS playback
            else:
                # Ball was already lost in previous frame. 
                # Skip CNN inference to prevent dropping to 2 FPS, only run CNN every N frames to search.
                use_lk = True 
                last_ball_pos = None
                
        # To save GPU compute on EdgePC, if we used LK successfully, we skip the heavy neural network forward pass.
        # But we must still call process_frame(skip_inference=True) to keep the internal 3-frame buffer populated.
        
        roi = None
        if last_ball_pos is not None:
            roi = (last_ball_pos[0][0][0], last_ball_pos[0][0][1])
            
        tn_x, tn_y, tn_conf = detector.process_frame(frame, skip_inference=use_lk, roi_center=roi)
        
        if not use_lk:
            if tn_x is not None and tn_y is not None:
                orig_h, orig_w = frame.shape[:2]
                x_pred = int(tn_x * orig_w / 1280)
                y_pred = int(tn_y * orig_h / 720)
                conf = tn_conf
                last_ball_pos = np.array([[[x_pred, y_pred]]], dtype=np.float32)
            else:
                x_pred, y_pred, conf = None, None, tn_conf
                last_ball_pos = None

        prev_gray = gray
        
        # 2. Draw Detection
        if x_pred is not None and y_pred is not None:
            color = (0, 255, 0) if use_lk else (0, 165, 255) # Green for LK, Orange for TrackNet
            cv2.circle(frame, (int(x_pred), int(y_pred)), 10, color, -1)
            label = f"LK Track" if use_lk else f"Ball conf:{conf}"
            cv2.putText(frame, label, (int(x_pred)+15, int(y_pred)-15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        
        inference_time = (time.time() - start_time) * 1000
        if frame_count % 15 == 0:
            mode = "LK Flow" if use_lk else "CNN"
            roi_mode = "ROI 256x256" if roi is not None else "Full 640x360"
            print(f"[Profiler] Frame {frame_count:03d} | Engine: {mode} ({roi_mode}) | Cost: {inference_time:.1f} ms")

        # FPS Limiter (e.g. lock to 24 FPS)
        elapsed = time.time() - start_time
        if args.max_fps > 0:
            target_delay = 1.0 / args.max_fps
            if elapsed < target_delay:
                time.sleep(target_delay - elapsed)
        # FPS overlay
        actual_fps = 1.0 / (time.time() - start_time + 1e-5)
        status_text = f"3D VALID (Session: {session_id}) | FPS: {actual_fps:.1f}" if is_3d_ready else f"2D ONLY (Press 'r' to calibrate) | FPS: {actual_fps:.1f}"
        color = (0, 255, 0) if is_3d_ready else (0, 0, 255)
        
        cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("Tennis Trajectory Demo", frame)
        
        if out_video:
            out_video.write(frame)

        # FPS Limiter (e.g. lock to 24 FPS)
        if not args.output: # Don't limit FPS if saving to file to process as fast as possible
            elapsed = time.time() - start_time
            if args.max_fps > 0:
                wait_time = max(1, int((1.0 / args.max_fps - elapsed) * 1000))
            else:
                # W4: During EdgePC optical flow skipped frames, LK completes in 1ms. 
                # If we don't lock the frame pacing, the video will fast-forward wildly.
                wait_time = max(1, int((1.0 / 30.0 - elapsed) * 1000))
        else:
            wait_time = 1
            
        key = cv2.waitKey(wait_time) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('r'):
            print("\n--- Hot Recalibration Triggered ---")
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
    if out_video:
        out_video.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
