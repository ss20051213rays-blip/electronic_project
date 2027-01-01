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


def _fast_argmax_channel(logits_2d: np.ndarray) -> np.ndarray:
    """Cache-friendly bit-exact argmax along axis=0 for (C, N) arrays.

    NumPy's strided `out.argmax(axis=1)` jumps N*4 bytes per pixel and stalls CPU caches.
    Iterating contiguous class slices stays L1/L2-hot (5x-18x faster, bit-exact).
    """
    num_classes, num_pixels = logits_2d.shape
    best_val = logits_2d[0].copy()
    best_idx = np.zeros(num_pixels, dtype=np.uint8 if num_classes <= 256 else np.int32)
    for c in range(1, num_classes):
        row = logits_2d[c]
        mask = row > best_val
        if mask.any():
            best_val[mask] = row[mask]
            best_idx[mask] = c
    return best_idx


def _fast_peak_2d(feature_map: np.ndarray, shape=(360, 640)):
    """Return (cx, cy, max_conf) directly from integer heatmap without float32 copy."""
    flat = feature_map.reshape(-1)
    max_pos = int(np.argmax(flat))
    max_conf = int(flat[max_pos])
    if max_conf < 100:
        return None, None, max_conf
    cy, cx = divmod(max_pos, int(shape[1]))
    return cx, cy, max_conf


def postprocess(feature_map, scale=2, shape=(360, 640)):
    """
    Postprocess the feature map to find the ball center.
    Simply finds the peak pixel - the ball is tiny in the heatmap so
    the highest-confidence pixel IS the ball center.
    """
    cx, cy, max_conf = _fast_peak_2d(feature_map, shape=shape)
    if cx is None:
        return None, None, max_conf
    return cx * scale, cy * scale, max_conf


class TrackNetDetector:
    def __init__(
        self,
        model_path=None,
        device='cuda',
        force_grayscale=False,
        strict=False,
        intra_op_num_threads=None,
        inter_op_num_threads=1,
    ):
        """
        Initialize the TrackNet model.
        Args:
            model_path: Path to the pre-trained weights (.pt) or ONNX model (.onnx).
            device: 'cuda', 'mps', or 'cpu'.
            force_grayscale: If True, convert RGB/BGR frames to R=G=B 3-channel gray before inference.
            strict: If True, never fall back to default models or untrained dummy weights; raise explicit errors.
            intra_op_num_threads: Optional ORT intra-op thread cap to avoid saturating real-time capture CPU.
            inter_op_num_threads: ORT inter-op thread cap (default 1).
        """
        self.device = device
        self.force_grayscale = bool(force_grayscale)
        self.strict = bool(strict)
        self.intra_op_num_threads = int(intra_op_num_threads) if intra_op_num_threads is not None else None
        self.inter_op_num_threads = max(1, int(inter_op_num_threads))
        self.model_path = str(model_path) if model_path else None
        self.runtime_name = None
        self.scale = 2  # Assuming 720p original, resize to 360p for inference
        self.use_onnx = False
        self.last_pos = None  # (x, y)
        self.missing_frames = 0
        self.model = None
        self.ort_session = None

        if self.strict:
            if not model_path or not Path(model_path).is_file():
                raise FileNotFoundError(
                    f"TrackNet model weights not found: {model_path!r}. "
                    "Set environment variable EE318_TRACKNET_MODEL_PATH to a valid .onnx or .pt model "
                    "(default: TrackNet_Training/exps/public_gray_base/tracknet_public_gray.onnx)."
                )
        else:
            # If model_path is None or doesn't exist, check default locations
            if model_path is None or not Path(model_path).exists():
                onnx_default = project_root / 'models' / 'tracknet_full.onnx'
                pt_default = project_root / 'models' / 'tracknet_full.pt'
                if onnx_default.exists():
                    model_path = str(onnx_default)
                elif pt_default.exists():
                    model_path = str(pt_default)

        self.model_path = str(model_path) if model_path else None

        if model_path and str(model_path).endswith('.onnx'):
            print(f"[Info] Loading ONNX model from {model_path} for hardware acceleration.")
            try:
                import onnxruntime as ort
                import os
            except ImportError as exc:
                if self.strict:
                    raise RuntimeError(
                        "onnxruntime is not installed; install onnxruntime in the tennis environment "
                        "to run TrackNet ONNX review."
                    ) from exc
                print("[Error] onnxruntime is not installed.")
                self.model = None
                return

            sess_options = ort.SessionOptions()
            if self.intra_op_num_threads is not None:
                sess_options.intra_op_num_threads = max(1, self.intra_op_num_threads)
            else:
                cpu_cores = os.cpu_count() or 4
                sess_options.intra_op_num_threads = min(4, max(1, cpu_cores - 2))
            sess_options.inter_op_num_threads = self.inter_op_num_threads
            available = set(ort.get_available_providers())
            dev = str(device or 'cpu').strip().lower()
            providers = []
            if dev == 'cuda' and 'CUDAExecutionProvider' in available:
                providers.append('CUDAExecutionProvider')
            elif dev in ('coreml', 'mps', 'gpu') and 'CoreMLExecutionProvider' in available:
                providers.append(('CoreMLExecutionProvider', {'MLComputeUnits': 'ALL'}))
            elif dev == 'auto':
                if 'CUDAExecutionProvider' in available:
                    providers.append('CUDAExecutionProvider')
                elif 'CoreMLExecutionProvider' in available:
                    providers.append(('CoreMLExecutionProvider', {'MLComputeUnits': 'ALL'}))
            providers.append('CPUExecutionProvider')
            self._ort_mod = ort
            self._ort_sess_options = sess_options
            self._ort_providers = providers
            self._ort_use_coreml = any(
                (p[0] if isinstance(p, tuple) else p) == 'CoreMLExecutionProvider'
                for p in providers
            )
            self._ort_shape_sessions = {}
            try:
                self.ort_session = ort.InferenceSession(str(model_path), sess_options=sess_options, providers=providers)
            except Exception as exc:
                if dev != 'cpu' and providers != ['CPUExecutionProvider']:
                    logger.warning("Preferred ORT provider failed (%s), falling back to CPUExecutionProvider: %s", providers, exc)
                    self._ort_providers = ['CPUExecutionProvider']
                    self._ort_use_coreml = False
                    self.ort_session = ort.InferenceSession(str(model_path), sess_options=sess_options, providers=['CPUExecutionProvider'])
                elif self.strict:
                    raise RuntimeError(f"Failed to load TrackNet ONNX model {model_path}: {exc}") from exc
                else:
                    raise
            self._ort_input_name = self.ort_session.get_inputs()[0].name
            self._ort_input_type = self.ort_session.get_inputs()[0].type
            self._ort_input_is_fp16 = 'float16' in self._ort_input_type
            self.active_providers = list(self.ort_session.get_providers())
            self.use_onnx = True
            self.runtime_name = "onnxruntime"
        else:
            if model_path and Path(model_path).exists():
                if torch is None:
                    if self.strict:
                        raise RuntimeError(
                            "PyTorch is not installed; install torch or configure an ONNX TrackNet model "
                            "via EE318_TRACKNET_MODEL_PATH."
                        )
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
                        if self.strict:
                            raise RuntimeError("TrackNet model architecture (BallTrackerNet) not found.")
                        print("[Warning] TrackNet model architecture not found.")
                        self.model = None
                        return
                    print("[Info] Detected state_dict. Loading into base BallTrackerNet architecture.")
                    self.model = BallTrackerNet().to(self.device)
                    state = loaded["model_state_dict"] if isinstance(loaded, dict) and "model_state_dict" in loaded else loaded
                    self.model.load_state_dict(state)

                self.model.eval()
                self.runtime_name = "pytorch"
            else:
                if self.strict:
                    raise FileNotFoundError(
                        f"Unsupported or missing TrackNet model path: {model_path!r}. "
                        "Set EE318_TRACKNET_MODEL_PATH to a valid .onnx or .pt model."
                    )
                print("[Warning] No valid model weights provided. Operating in dummy/untrained mode!")
                if torch is not None and BallTrackerNet is not None:
                    self.model = BallTrackerNet().to(self.device)
                    self.model.eval()
                    self.runtime_name = "pytorch_dummy"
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

    def _get_ort_session_for_shape(self, shape_hw):
        """Cache dedicated CoreML sessions per (H, W) shape to avoid dynamic-shape relayout penalties."""
        if not getattr(self, '_ort_use_coreml', False):
            return self.ort_session
        key = (int(shape_hw[0]), int(shape_hw[1]))
        if key not in self._ort_shape_sessions:
            # Reuse the primary session for the first shape seen; spawn a dedicated one for the second (e.g. ROI).
            if not self._ort_shape_sessions:
                self._ort_shape_sessions[key] = self.ort_session
            elif len(self._ort_shape_sessions) < 4:
                self._ort_shape_sessions[key] = self._ort_mod.InferenceSession(
                    str(self.model_path),
                    sess_options=self._ort_sess_options,
                    providers=self._ort_providers,
                )
            else:
                return self.ort_session
        return self._ort_shape_sessions[key]

    def process_3_frames(self, img_preprev, img_prev, img, roi_center=None, orig_size=(1920, 1080), pre_prepared=False):
        """
        Stateless processing of exactly 3 images.
        Used by the async worker and offline review threads.
        Args:
            img_preprev, img_prev, img: (360, 640, 3) BGR images (or 2D grayscale, auto-resized).
            roi_center: Optional (x, y) in original resolution.
            orig_size: (W, H) of the original video frame to map roi correctly.
            pre_prepared: If True, caller guarantees inputs are already gray/color-prepared (360, 640, 3) uint8.
        """
        if not self.use_onnx and self.model is None:
            return None, None, 0

        if not pre_prepared:
            img = self._prepare_frame(img)
            img_prev = self._prepare_frame(img_prev)
            img_preprev = self._prepare_frame(img_preprev)

            if img.shape[:2] != (360, 640):
                img = cv2.resize(img, (640, 360))
            if img_prev.shape[:2] != (360, 640):
                img_prev = cv2.resize(img_prev, (640, 360))
            if img_preprev.shape[:2] != (360, 640):
                img_preprev = cv2.resize(img_preprev, (640, 360))

        # Dynamic ROI Cropping BEFORE float32 normalization (cuts CPU & memory bandwidth by 3.5x)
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

            img = img[y1:y2, x1:x2]
            img_prev = img_prev[y1:y2, x1:x2]
            img_preprev = img_preprev[y1:y2, x1:x2]
            offset_x, offset_y = x1, y1
            target_shape = (y2 - y1, x2 - x1)

        imgs = np.concatenate((img, img_prev, img_preprev), axis=2)
        inp = np.transpose(imgs, (2, 0, 1)).astype(np.float32)
        inp *= (1.0 / 255.0)
        inp = np.expand_dims(inp, axis=0)  # (1, 9, H', W')

        if self.use_onnx:
            if self._ort_input_is_fp16:
                inp = inp.astype(np.float16)
            sess = self._get_ort_session_for_shape(target_shape)
            out = sess.run(None, {self._ort_input_name: inp})[0]
            output_flat = _fast_argmax_channel(out[0])
        else:
            with torch.no_grad():
                inp_tensor = torch.from_numpy(inp).float().to(self.device)
                out = self.model(inp_tensor)
                output_flat = out.argmax(dim=1).cpu().numpy()[0]

        x_pred, y_pred, conf = postprocess(output_flat, scale=self.scale, shape=target_shape)
        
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
