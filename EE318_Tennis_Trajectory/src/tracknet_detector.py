import cv2
import numpy as np
from pathlib import Path
from collections import deque
import sys
import logging

logger = logging.getLogger(__name__)

try:
    import torch
except ImportError:
    torch = None

# Ensure tracknet_pytorch can be imported if needed
current_dir = Path(__file__).parent
project_root = current_dir.parent
sys.path.insert(0, str(project_root / 'tracknet_pytorch'))

try:
    from model import BallTrackerNet
except ImportError:
    BallTrackerNet = None


def postprocess(feature_map, scale=2, shape=(360, 640)):
    """
    Postprocess the feature map to find the ball center.
    Simply finds the peak pixel - the ball is tiny in the heatmap so
    the highest-confidence pixel IS the ball center.
    """
    max_conf = int(np.max(feature_map))
    
    if max_conf < 100:
        return None, None, max_conf

    feature_map = feature_map.reshape(shape)
    
    # Find the single highest-confidence pixel
    _, _, _, maxLoc = cv2.minMaxLoc(feature_map.astype(np.float32))
    cx, cy = maxLoc  # (x, y) in heatmap coords
    
    x = cx * scale
    y = cy * scale
    
    return x, y, max_conf


class TrackNetDetector:
    def __init__(self, model_path=None, device='cuda', force_grayscale=False):
        """
        Initialize the TrackNet model.
        Args:
            model_path: Path to the pre-trained weights (.pt) or ONNX model (.onnx).
            device: 'cuda', 'mps', or 'cpu'.
            force_grayscale: If True, convert RGB/BGR frames to R=G=B 3-channel gray before inference.
        """
        self.device = device
        self.force_grayscale = bool(force_grayscale)
        self.scale = 2  # Assuming 720p original, resize to 360p for inference
        self.use_onnx = False
        self.last_pos = None  # (x, y)
        self.missing_frames = 0
        self.model = None
        self.ort_session = None
        
        # If model_path is None or doesn't exist, check default locations
        if model_path is None or not Path(model_path).exists():
            onnx_default = project_root / 'models' / 'tracknet_full.onnx'
            pt_default = project_root / 'models' / 'tracknet_full.pt'
            if onnx_default.exists():
                model_path = str(onnx_default)
            elif pt_default.exists():
                model_path = str(pt_default)

        if model_path and str(model_path).endswith('.onnx'):
            print(f"[Info] Loading ONNX model from {model_path} for hardware acceleration.")
            try:
                import onnxruntime as ort
                import os
                sess_options = ort.SessionOptions()
                cpu_cores = os.cpu_count() or 4
                sess_options.intra_op_num_threads = min(4, max(1, cpu_cores - 2))
                sess_options.inter_op_num_threads = 1
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if device == 'cuda' else ['CPUExecutionProvider']
                self.ort_session = ort.InferenceSession(str(model_path), sess_options=sess_options, providers=providers)
                self.use_onnx = True
            except ImportError:
                print("[Error] onnxruntime is not installed.")
                self.model = None
                return
        else:
            if model_path and Path(model_path).exists():
                if torch is None:
                    print("[Error] PyTorch is not installed. Please install torch or use ONNX model.")
                    self.model = None
                    return
                print(f"[Info] Loading PyTorch weights from {model_path}")
                loaded = torch.load(model_path, map_location=self.device, weights_only=False)
                if isinstance(loaded, torch.nn.Module):
                    print("[Info] Detected full model object (e.g. from structural pruning).")
                    self.model = loaded.to(self.device)
                else:
                    if BallTrackerNet is None:
                        print("[Warning] TrackNet model architecture not found.")
                        self.model = None
                        return
                    print("[Info] Detected state_dict. Loading into base BallTrackerNet architecture.")
                    self.model = BallTrackerNet().to(self.device)
                    self.model.load_state_dict(loaded)
                
                self.model.eval()
            else:
                print("[Warning] No valid model weights provided. Operating in dummy/untrained mode!")
                if torch is not None and BallTrackerNet is not None:
                    self.model = BallTrackerNet().to(self.device)
                    self.model.eval()
                else:
                    self.model = None
                
    def _prepare_frame(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.ndim == 3 and frame.shape[2] == 1:
            return np.repeat(frame, 3, axis=2)
        if self.force_grayscale:
            gray = cv2.cvtColor(frame[:, :, :3], cv2.COLOR_BGR2GRAY)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return frame

    def process_3_frames(self, img_preprev, img_prev, img, roi_center=None, orig_size=(1920, 1080)):
        """
        Stateless processing of exactly 3 images.
        Used by the async worker thread.
        Args:
            img_preprev, img_prev, img: (360, 640, 3) BGR images (or 2D grayscale, auto-resized).
            roi_center: Optional (x, y) in original resolution.
            orig_size: (W, H) of the original video frame to map roi correctly.
        """
        if not self.use_onnx and self.model is None:
            return None, None, 0

        img = self._prepare_frame(img)
        img_prev = self._prepare_frame(img_prev)
        img_preprev = self._prepare_frame(img_preprev)

        if img.shape[:2] != (360, 640):
            img = cv2.resize(img, (640, 360))
        if img_prev.shape[:2] != (360, 640):
            img_prev = cv2.resize(img_prev, (640, 360))
        if img_preprev.shape[:2] != (360, 640):
            img_preprev = cv2.resize(img_preprev, (640, 360))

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
            
            if x2 - x1 < crop_size:
                x1 = max(0, x2 - crop_size)
            if y2 - y1 < crop_size:
                y1 = max(0, y2 - crop_size)
            
            imgs = imgs[:, y1:y2, x1:x2]
            offset_x, offset_y = x1, y1
            target_shape = (y2 - y1, x2 - x1)
            
        inp = np.expand_dims(imgs, axis=0)  # (1, 9, H', W')
        
        if self.use_onnx:
            input_name = self.ort_session.get_inputs()[0].name
            input_type = self.ort_session.get_inputs()[0].type
            
            if 'float16' in input_type:
                inp = inp.astype(np.float16)
                
            ort_inputs = {input_name: inp}
            out = self.ort_session.run(None, ort_inputs)[0]
            output = out.argmax(axis=1)  # (1, H'*W')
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
        
        # Outlier Rejection / Tracking Filter State
        if x_pred is not None and y_pred is not None:
            self.last_pos = (x_pred, y_pred)
            self.missing_frames = 0
        else:
            self.missing_frames += 1
            
        return x_pred, y_pred, conf

    def process_frame(self, frame):
        """
        Convenience single-frame wrapper that buffers the last 3 frames internally.
        """
        if not hasattr(self, '_internal_buf'):
            self._internal_buf = deque(maxlen=3)
        h, w = frame.shape[:2]
        prepared = self._prepare_frame(frame)
        resized = cv2.resize(prepared, (640, 360))
        self._internal_buf.append(resized)
        if len(self._internal_buf) < 3:
            return None, None, 0
        return self.process_3_frames(
            self._internal_buf[0], self._internal_buf[1], self._internal_buf[2],
            orig_size=(w, h)
        )


if __name__ == '__main__':
    print("Testing TrackNetDetector module...")
    
    current_dir = Path(__file__).parent
    project_root = current_dir.parent
    
    onnx_path = project_root / 'models' / 'tracknet_full.onnx'
    pt_path = project_root / 'models' / 'tracknet_full.pt'
    model_path = str(onnx_path) if onnx_path.exists() else str(pt_path)
    
    detector = TrackNetDetector(model_path=model_path, device='cpu')
    
    # Test process_3_frames with synthetic frames
    dummy_f0 = np.zeros((360, 640, 3), dtype=np.uint8)
    dummy_f1 = np.zeros((360, 640, 3), dtype=np.uint8)
    dummy_f2 = np.zeros((360, 640, 3), dtype=np.uint8)
    
    x, y, conf = detector.process_3_frames(dummy_f0, dummy_f1, dummy_f2, orig_size=(1280, 720))
    print(f"Synthetic 3-frame test result: x={x}, y={y}, conf={conf}")
    
    # Test convenience process_frame wrapper
    for i in range(4):
        test_frame = np.full((720, 1280, 3), i * 30, dtype=np.uint8)
        x, y, conf = detector.process_frame(test_frame)
        print(f"Stream frame {i+1}: position=({x}, {y}), conf={conf}")
    print("TrackNetDetector test completed successfully.")
