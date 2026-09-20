import cv2
import torch
import numpy as np
from pathlib import Path
from collections import deque
import sys

# Ensure tracknet_pytorch can be imported
current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root / 'tracknet_pytorch'))

try:
    from model import BallTrackerNet
except ImportError:
    BallTrackerNet = None


def postprocess(feature_map, scale=2):
    """
    Postprocess the feature map to find the ball center using confidence threshold.
    """
    # Find the maximum confidence value in the heatmap
    max_conf = int(np.max(feature_map))
    
    if max_conf < 150:
        # Confidence too low, reject
        return None, None, max_conf

    feature_map = feature_map.reshape((360, 640))
    feature_map = feature_map.astype(np.uint8)
    
    # Thresholding
    ret, heatmap = cv2.threshold(feature_map, 127, 255, cv2.THRESH_BINARY)
    
    # Instead of HoughCircles, just find the center of mass of the largest contour
    # or the peak pixel to be more robust than HoughCircles which can fail on shapes
    contours, _ = cv2.findContours(heatmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    x, y = None, None
    if contours:
        # Pick the largest contour (most likely the ball)
        largest_contour = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest_contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            x = cx * scale
            y = cy * scale

    return x, y, max_conf


class TrackNetDetector:
    def __init__(self, model_path=None, device='cuda'):
        """
        Initialize the TrackNet model.
        Args:
            model_path: Path to the pre-trained weights (.pt) or ONNX model (.onnx).
            device: 'cuda' or 'cpu'.
        """
        self.device = device
        self.frame_queue = deque(maxlen=3)
        self.scale = 2  # Assuming 720p original, resize to 360p for inference
        self.use_onnx = False
        self.last_pos = None  # (x, y)
        self.missing_frames = 0
        
        if model_path and str(model_path).endswith('.onnx'):
            print(f"[Info] Loading ONNX model from {model_path} for hardware acceleration.")
            try:
                import onnxruntime as ort
                providers = ['CUDAExecutionProvider'] if device == 'cuda' else ['CPUExecutionProvider']
                self.ort_session = ort.InferenceSession(model_path, providers=providers)
                self.use_onnx = True
            except ImportError:
                print("[Error] onnxruntime is not installed. Fallback to PyTorch is not possible without .pt file.")
                self.model = None
                return
        else:
            if BallTrackerNet is None:
                print("[Warning] TrackNet model not found. Please clone the repository properly.")
                self.model = None
                return

            self.model = BallTrackerNet().to(self.device)
            self.model.eval()
            
            if model_path and Path(model_path).exists():
                print(f"[Info] Loading PyTorch weights from {model_path}")
                state_dict = torch.load(model_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
            else:
                print("[Warning] No valid model weights provided. Operating in dummy/untrained mode!")
                
    def process_frame(self, frame, skip_inference=False):
        """
        Process a single BGR frame and return ball coordinates (x, y, conf) or (None, None, 0).
        Args:
            frame: numpy array of shape (H, W, 3) in BGR format
            skip_inference: If True, only buffer the frame but do not run neural network inference.
        """
        if not self.use_onnx and self.model is None:
            return None, None, 0
            
        # Resize frame for model input
        img = cv2.resize(frame, (640, 360))
        self.frame_queue.append(img)
        
        if len(self.frame_queue) < 3 or skip_inference:
            # Need 3 frames to predict, or we are manually skipping inference to save GPU
            return None, None, 0
            
        # Extract the 3 frames
        img, img_prev, img_preprev = self.frame_queue[2], self.frame_queue[1], self.frame_queue[0]
        
        # Concatenate channels (H, W, 9)
        imgs = np.concatenate((img, img_prev, img_preprev), axis=2)
        imgs = imgs.astype(np.float32) / 255.0
        imgs = np.rollaxis(imgs, 2, 0)  # (9, H, W)
        inp = np.expand_dims(imgs, axis=0)  # (1, 9, H, W)
        
        if self.use_onnx:
            ort_inputs = {self.ort_session.get_inputs()[0].name: inp}
            out = self.ort_session.run(None, ort_inputs)[0]
            output = out.argmax(axis=1) # (1, 230400)
        else:
            with torch.no_grad():
                inp_tensor = torch.from_numpy(inp).float().to(self.device)
                out = self.model(inp_tensor)
                output = out.argmax(dim=1).cpu().numpy()  # (1, 230400)
            
        x_pred, y_pred, conf = postprocess(output[0], scale=self.scale)
        
        # Simple Outlier Rejection / Tracking Filter
        if x_pred is not None and y_pred is not None:
            if self.last_pos is not None and self.missing_frames < 5:
                dist = ((x_pred - self.last_pos[0])**2 + (y_pred - self.last_pos[1])**2)**0.5
                if dist > 250: # Teleportation detected, likely a false positive
                    self.missing_frames += 1
                    return None, None, conf
            self.last_pos = (x_pred, y_pred)
            self.missing_frames = 0
        else:
            self.missing_frames += 1
            
        return x_pred, y_pred, conf

if __name__ == '__main__':
    # Unit test with actual weights and images
    import os
    print("Testing TrackNetDetector module...")
    
    current_dir = Path(__file__).parent
    project_root = current_dir.parent
    weights_path = project_root / 'models' / 'pruned_final_model.pt'
    
    detector = TrackNetDetector(model_path=str(weights_path), device='cpu')
    
    img_dir = project_root / 'data' / 'Dataset' / 'game1' / 'Clip1'
    if img_dir.exists():
        for i in range(4):
            img_path = img_dir / f"{i:04d}.jpg"
            if img_path.exists():
                frame = cv2.imread(str(img_path))
                x, y, conf = detector.process_frame(frame)
                print(f"Frame {i:04d}.jpg: Output ball position = ({x}, {y}) [conf={conf:.2f}]")
            else:
                print(f"Frame {img_path} not found")
    else:
        print("Dataset not found, using dummy frames")
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        for i in range(4):
            x, y, conf = detector.process_frame(dummy_frame)
            print(f"Frame {i+1}: Output ball position = ({x}, {y}) [conf={conf:.2f}]")

