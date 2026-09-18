import cv2
import time
import logging

class CameraCapture:
    """
    V4L2 / USB Camera stream capture class.
    Handles timestamping, FPS calculation, and frame drop monitoring.
    """
    def __init__(self, device_id=0, width=1280, height=720, target_fps=60):
        self.device_id = device_id
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.cap = cv2.VideoCapture(device_id)
        
        # Configure the camera
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, target_fps)
        
        self.actual_width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        self.actual_height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        self.actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        
        logging.info(f"Camera opened. Requested: {width}x{height}@{target_fps}fps. "
                     f"Actual: {self.actual_width}x{self.actual_height}@{self.actual_fps}fps.")
        
        self.frame_count = 0
        self.start_time = time.time()
        
    def read_frame(self):
        ret, frame = self.cap.read()
        timestamp = time.time()
        
        if ret:
            self.frame_count += 1
            
        return ret, frame, timestamp
        
    def get_fps_stats(self):
        elapsed = time.time() - self.start_time
        if elapsed > 0:
            return self.frame_count / elapsed
        return 0.0
        
    def release(self):
        self.cap.release()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # 尝试打开默认相机设备
    cam = CameraCapture(device_id=0)
    
    print("Press 'q' to quit.")
    
    while True:
        ret, frame, ts = cam.read_frame()
        if not ret:
            logging.error("Failed to read frame.")
            break
            
        # 在画面上显示实时帧率
        fps = cam.get_fps_stats()
        cv2.putText(frame, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Camera Capture Test", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cam.release()
    cv2.destroyAllWindows()

