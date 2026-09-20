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


def postprocess(feature_map, scale=2, shape=(360, 640)):
    """
    Postprocess the feature map to find the ball center using confidence threshold.
    """
    # Find the maximum confidence value in the heatmap
    max_conf = int(np.max(feature_map))
    
    if max_conf < 100:
        # Confidence too low, reject
        return None, None, max_conf

    feature_map = feature_map.reshape(shape)
    
    # Use dynamic thresholding to catch blurry hits, but keep a noise floor
    thresh_val = max(80, int(max_conf * 0.5))
    ret, heatmap = cv2.threshold(feature_map.astype(np.uint8), thresh_val, 255, cv2.THRESH_BINARY)
    
    contours, _ = cv2.findContours(heatmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    x, y = None, None
    if contours:
        # Find the pixel with the absolute highest confidence
        _, _, _, maxLoc = cv2.minMaxLoc(feature_map)
        target_max_x, target_max_y = maxLoc
        
        # Select the contour that contains the maxLoc (or is closest to it)
        best_contour = None
        for cnt in contours:
            # cv2.pointPolygonTest returns >= 0 if point is inside or on edge
            if cv2.pointPolygonTest(cnt, (target_max_x, target_max_y), False) >= 0:
                best_contour = cnt
                break
                
        # Fallback to the contour with the highest peak if pointPolygonTest fails (e.g. weird shapes)
        if best_contour is None:
            best_contour = max(contours, key=lambda c: np.max(feature_map[c[:, 0, 1], c[:, 0, 0]]))
            
        M = cv2.moments(best_contour)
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
                import os
                sess_options = ort.SessionOptions()
                cpu_cores = os.cpu_count() or 4
                # EdgePC & High-End CPU Defense: Cap at 4 threads to prevent cache thrashing
                sess_options.intra_op_num_threads = min(4, max(1, cpu_cores - 2))
                sess_options.inter_op_num_threads = 1
                providers = ['CUDAExecutionProvider'] if device == 'cuda' else ['CPUExecutionProvider']
                self.ort_session = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)
                self.use_onnx = True
            except ImportError:
                print("[Error] onnxruntime is not installed. Fallback to PyTorch is not possible without .pt file.")
                self.model = None
                return
        else:
            if model_path and Path(model_path).exists():
                print(f"[Info] Loading PyTorch weights from {model_path}")
                loaded = torch.load(model_path, map_location=self.device, weights_only=False)
                if isinstance(loaded, torch.nn.Module):
                    print("[Info] Detected full model object (e.g. from structural pruning).")
                    self.model = loaded.to(self.device)
                else:
                    if BallTrackerNet is None:
                        print("[Warning] TrackNet model not found. Please clone the repository properly.")
                        self.model = None
                        return
                    print("[Info] Detected state_dict. Loading into base BallTrackerNet architecture.")
                    self.model = BallTrackerNet().to(self.device)
                    self.model.load_state_dict(loaded)
                
                self.model.eval()
            else:
                print("[Warning] No valid model weights provided. Operating in dummy/untrained mode!")
                if BallTrackerNet is not None:
                    self.model = BallTrackerNet().to(self.device)
                    self.model.eval()
                else:
                    self.model = None
                
    def process_3_frames(self, img_preprev, img_prev, img, roi_center=None, orig_size=(1920, 1080)):
        """
        Stateless processing of exactly 3 pre-resized (640x360) images.
        Used by the async worker thread.
        Args:
            img_preprev, img_prev, img: (360, 640, 3) BGR images.
            roi_center: Optional (x, y) in original resolution.
            orig_size: (W, H) of the original video frame to map roi correctly.
        """
        if not self.use_onnx and self.model is None:
            return None, None, 0
            
        imgs = np.concatenate((img, img_prev, img_preprev), axis=2)
        imgs = imgs.astype(np.float32) / 255.0
        imgs = np.rollaxis(imgs, 2, 0)  # (9, H, W) -> (9, 360, 640)
        
        # Dynamic ROI Cropping
        offset_x, offset_y = 0, 0
        target_shape = (360, 640)
        crop_size = 256
        if roi_center is not None:
            orig_w, orig_h = orig_size
            cx = int(roi_center[0] * 640 / orig_w)
            cy = int(roi_center[1] * 360 / orig_h)
            
            x1 = max(0, cx - crop_size // 2)
            y1 = max(0, cy - crop_size // 2)
            x2 = min(640, x1 + crop_size)
            y2 = min(360, y1 + crop_size)
            
            # Adjust x1, y1 if near borders to ensure crop_size x crop_size if possible
            if x2 - x1 < crop_size: x1 = max(0, x2 - crop_size)
            if y2 - y1 < crop_size: y1 = max(0, y2 - crop_size)
            
            imgs = imgs[:, y1:y2, x1:x2]
            offset_x, offset_y = x1, y1
            target_shape = (y2 - y1, x2 - x1)
            
        inp = np.expand_dims(imgs, axis=0)  # (1, 9, H', W')
        
        if self.use_onnx:
            # Warning: ONNX might fail if dynamic shapes were not enabled during export
            # If dynamic shapes weren't properly exported, this will crash. We will try-except.
            input_name = self.ort_session.get_inputs()[0].name
            input_type = self.ort_session.get_inputs()[0].type
            
            # Automatically cast to FP16 if the model is quantized
            if 'float16' in input_type:
                inp = inp.astype(np.float16)
                
            ort_inputs = {input_name: inp}
            out = self.ort_session.run(None, ort_inputs)[0]
            output = out.argmax(axis=1) # (1, H'*W')
        else:
            with torch.no_grad():
                inp_tensor = torch.from_numpy(inp).float().to(self.device)
                out = self.model(inp_tensor)
                output = out.argmax(dim=1).cpu().numpy()  
            
        x_pred, y_pred, conf = postprocess(output[0], scale=self.scale, shape=target_shape)
        
        if x_pred is not None and y_pred is not None:
            x_pred += offset_x * self.scale
            y_pred += offset_y * self.scale
            
            orig_w, orig_h = orig_size
            x_pred = float(x_pred * orig_w / 1280.0)
            y_pred = float(y_pred * orig_h / 720.0)
        
        # Simple Outlier Rejection / Tracking Filter
        if x_pred is not None and y_pred is not None:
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
    weights_path = project_root / 'models' / 'tracknet_full.pt'
    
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

