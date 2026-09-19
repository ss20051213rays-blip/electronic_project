"""实时演示流水线 (多线程加速版)"""
import cv2
import argparse
from pathlib import Path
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
    parser.add_argument("--model", type=str, default="models/model_best.pt", help="Path to ONNX/PT model")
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
    print(f"Loading TrackNet Detector from {args.model} on {device_to_use}...")
    detector = TrackNetDetector(model_path=args.model, device=device_to_use)
    
    source = args.video if args.video else args.device
    cap = VideoCaptureThreaded(source)
    if not cap.start():
        print(f"Error: Cannot open source {source}")
        return

    print("\nStarting live demo (Multi-threaded Pipeline).")
    print("Press 'q' to quit, 'r' to recalibrate extrinsics (hot update).")

    while True:
        start_time = time.time()
        ret, frame = cap.read()
        if not ret or frame is None:
            print("End of video stream.")
            break

        # 1. 2D Ball Detection
        x_pred, y_pred = detector.process_frame(frame)
        
        # 2. Draw Detection
        if x_pred is not None and y_pred is not None:
            cv2.circle(frame, (int(x_pred), int(y_pred)), 10, (0, 165, 255), -1)
            cv2.putText(frame, f"Ball: ({int(x_pred)}, {int(y_pred)})", (int(x_pred)+15, int(y_pred)-15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

        # FPS overlay
        fps = 1.0 / (time.time() - start_time + 1e-5)
        status_text = f"3D VALID (Session: {session_id}) | FPS: {fps:.1f}" if is_3d_ready else f"2D ONLY (Press 'r' to calibrate) | FPS: {fps:.1f}"
        color = (0, 255, 0) if is_3d_ready else (0, 0, 255)
        
        cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("Tennis Trajectory Demo", frame)
        
        key = cv2.waitKey(1) & 0xFF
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
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
