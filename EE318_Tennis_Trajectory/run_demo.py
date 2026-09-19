"""项目主入口占位；W8 完成实时演示流水线。"""
import cv2
import argparse
from src.calibration_manager import CalibrationManager
from src.calibrate import calibrate_extrinsic

def main():
    parser = argparse.ArgumentParser(description="Tennis Trajectory Demo")
    parser.add_argument("--mode", type=str, default="realtime_3d", choices=["realtime_3d", "capture"])
    parser.add_argument("--device", type=int, default=0, help="Camera device index")
    args = parser.parse_args()

def main() -> None:
    print("EE318 Tennis Trajectory demo pipeline is not implemented yet.")
    print("See docs/可执行任务清单.md for the implementation schedule.")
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
        print("Please point camera at the court markers and press 'r' to calibrate.")

    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        print(f"Error: Cannot open camera {args.device}")
        return

    print("\nStarting live demo.")
    print("Press 'q' to quit.")
    print("Press 'r' to recalibrate extrinsics (hot update).")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Display calibration status overlay
        status_text = f"3D VALID (Session: {session_id})" if is_3d_ready else "2D ONLY (Press 'r' to calibrate)"
        color = (0, 255, 0) if is_3d_ready else (0, 0, 255)
        
        cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        # Here we would normally run 2D detection and 3D lifting
        # For W2, we just demonstrate the status and hot updating
        
        cv2.imshow("Tennis Trajectory Demo", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            print("\n--- Hot Recalibration Triggered ---")
            # Save the frame to a temp file for calibrate_extrinsic to read
            # (or we could refactor calibrate_extrinsic to take a frame directly, but file is fine for demo)
            temp_img = "data/temp_calib_frame.jpg"
            cv2.imwrite(temp_img, frame)
            
            # Recalibrate
            calibrate_extrinsic(temp_img)
            
            # Reload status
            rvec, tvec, session_id = manager.load_extrinsic()
            if rvec is not None:
                print(f"Hot update successful. New Session: {session_id}")
                is_3d_ready = True
                # Here we would also reset Kalman filter state and old 3D points
            else:
                print("Hot update failed. Falling back to 2D only.")
                is_3d_ready = False

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
