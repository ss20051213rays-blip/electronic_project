import cv2
import time
import queue
import logging
import threading
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, Union

logger = logging.getLogger(__name__)


def probe_and_lock_camera_hardware(
    cap: cv2.VideoCapture,
    exposure: Optional[float] = None,
    focus: Optional[float] = None,
    white_balance: Optional[float] = None
) -> Dict[str, Any]:
    """
    Probe and attempt to lock camera hardware controls (exposure, focus, white balance).
    If the device / OS driver does not support setting or querying, records this explicitly
    in the metadata structure, preventing false assumptions of lock success.

    Returns:
        Dict[str, Dict[str, Any]]: Detailed status for exposure, focus, and white_balance.
    """
    result = {
        "exposure": {
            "supported": False,
            "locked": False,
            "auto_disabled": False,
            "requested_value": exposure,
            "actual_value": None,
            "details": ""
        },
        "focus": {
            "supported": False,
            "locked": False,
            "auto_disabled": False,
            "requested_value": focus,
            "actual_value": None,
            "details": ""
        },
        "white_balance": {
            "supported": False,
            "locked": False,
            "auto_disabled": False,
            "requested_value": white_balance,
            "actual_value": None,
            "details": ""
        }
    }

    if cap is None or not cap.isOpened():
        for k in result:
            result[k]["details"] = "Capture device is not opened"
        return result

    # 1. Exposure probing and locking
    try:
        init_auto_exp = cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
        init_exp = cap.get(cv2.CAP_PROP_EXPOSURE)
        exp_queriable = (init_exp is not None and init_exp != -1)

        set_auto_ok = False
        # Try known manual exposure modes (1 for Linux V4L2, 0.25 for manual on some backends, 0 for off)
        for manual_val in [1, 0.25, 0]:
            try:
                if cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual_val):
                    set_auto_ok = True
                    break
            except Exception:
                pass

        set_exp_ok = False
        target_exp = exposure if exposure is not None else (init_exp if exp_queriable and init_exp > 0 else None)
        if target_exp is not None:
            try:
                set_exp_ok = cap.set(cv2.CAP_PROP_EXPOSURE, float(target_exp))
            except Exception:
                set_exp_ok = False

        curr_auto_exp = cap.get(cv2.CAP_PROP_AUTO_EXPOSURE)
        curr_exp = cap.get(cv2.CAP_PROP_EXPOSURE)

        locked = False
        if exposure is not None:
            locked = bool(set_exp_ok and (curr_exp == float(target_exp) or set_auto_ok))
        else:
            locked = bool(set_auto_ok)

        supported = bool(exp_queriable or set_auto_ok or set_exp_ok)
        result["exposure"]["supported"] = supported
        result["exposure"]["locked"] = locked
        result["exposure"]["auto_disabled"] = set_auto_ok
        result["exposure"]["actual_value"] = curr_exp if curr_exp != -1 else None
        result["exposure"]["details"] = (
            f"auto_exp={curr_auto_exp}, exp={curr_exp}" if supported else "Exposure control not supported by device/driver"
        )
    except Exception as e:
        result["exposure"]["details"] = f"Exception during exposure probe/lock: {e}"

    # 2. Focus probing and locking
    try:
        init_auto_focus = cap.get(cv2.CAP_PROP_AUTOFOCUS)
        init_focus = cap.get(cv2.CAP_PROP_FOCUS)
        focus_queriable = (init_focus is not None and init_focus != -1)

        set_auto_focus_ok = False
        try:
            set_auto_focus_ok = cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        except Exception:
            pass

        set_focus_ok = False
        target_focus = focus if focus is not None else (init_focus if focus_queriable and init_focus >= 0 else None)
        if target_focus is not None:
            try:
                set_focus_ok = cap.set(cv2.CAP_PROP_FOCUS, float(target_focus))
            except Exception:
                pass

        curr_auto_focus = cap.get(cv2.CAP_PROP_AUTOFOCUS)
        curr_focus = cap.get(cv2.CAP_PROP_FOCUS)

        locked = False
        if focus is not None:
            locked = bool(set_focus_ok and (curr_focus == float(target_focus) or set_auto_focus_ok))
        else:
            locked = bool(set_auto_focus_ok)

        supported = bool(focus_queriable or set_auto_focus_ok or set_focus_ok)
        result["focus"]["supported"] = supported
        result["focus"]["locked"] = locked
        result["focus"]["auto_disabled"] = set_auto_focus_ok
        result["focus"]["actual_value"] = curr_focus if curr_focus != -1 else None
        result["focus"]["details"] = (
            f"auto_focus={curr_auto_focus}, focus={curr_focus}" if supported else "Focus control not supported by device/driver"
        )
    except Exception as e:
        result["focus"]["details"] = f"Exception during focus probe/lock: {e}"

    # 3. White Balance probing and locking
    try:
        auto_wb_prop = getattr(cv2, 'CAP_PROP_AUTO_WB', None)
        wb_temp_prop = getattr(cv2, 'CAP_PROP_WB_TEMPERATURE', None)

        init_auto_wb = cap.get(auto_wb_prop) if auto_wb_prop is not None else -1
        init_wb = cap.get(wb_temp_prop) if wb_temp_prop is not None else -1
        wb_queriable = (init_wb is not None and init_wb != -1)

        set_auto_wb_ok = False
        if auto_wb_prop is not None:
            try:
                set_auto_wb_ok = cap.set(auto_wb_prop, 0)
            except Exception:
                pass

        set_wb_ok = False
        target_wb = white_balance if white_balance is not None else (init_wb if wb_queriable and init_wb > 0 else None)
        if target_wb is not None and wb_temp_prop is not None:
            try:
                set_wb_ok = cap.set(wb_temp_prop, float(target_wb))
            except Exception:
                pass

        curr_auto_wb = cap.get(auto_wb_prop) if auto_wb_prop is not None else -1
        curr_wb = cap.get(wb_temp_prop) if wb_temp_prop is not None else -1

        locked = False
        if white_balance is not None:
            locked = bool(set_wb_ok and (curr_wb == float(target_wb) or set_auto_wb_ok))
        else:
            locked = bool(set_auto_wb_ok)

        supported = bool(wb_queriable or set_auto_wb_ok or set_wb_ok)
        result["white_balance"]["supported"] = supported
        result["white_balance"]["locked"] = locked
        result["white_balance"]["auto_disabled"] = set_auto_wb_ok
        result["white_balance"]["actual_value"] = curr_wb if curr_wb != -1 else None
        result["white_balance"]["details"] = (
            f"auto_wb={curr_auto_wb}, wb_temp={curr_wb}" if supported else "White balance control not supported by device/driver"
        )
    except Exception as e:
        result["white_balance"]["details"] = f"Exception during white balance probe/lock: {e}"

    return result


class CameraCapture:
    """
    Threaded video/camera stream capture class.
    Decouples frame acquisition from downstream processing, supporting:
      - USB / V4L2 cameras (device index) and video files (filepath)
      - High-precision monotonic nanosecond timestamping (time.monotonic_ns())
      - Hardware/driver timestamp retrieval (cv2.CAP_PROP_POS_MSEC)
      - Hardware parameters probing and locking (exposure, focus, white balance)
      - Dropped frame tracking and real-time FPS statistics
      - Graceful thread join and resource cleanup
    """
    def __init__(self, source=0, width=1280, height=720, target_fps=60, buffer_size=3, drop_on_overflow=None):
        """
        source: Camera device index (int or str digit) or video file path (str/Path).
        width, height: Requested frame resolution for live cameras.
        target_fps: Requested capture frame rate for live cameras.
        buffer_size: Queue buffer capacity.
        drop_on_overflow: Whether to drop the oldest frame when the buffer is full.
                          Defaults to True for live cameras, False for video files.
        """
        if isinstance(source, str) and source.isdigit():
            self.device_id = int(source)
        else:
            self.device_id = source

        self.is_video_file = isinstance(self.device_id, (str, Path)) and not str(self.device_id).isdigit()
        if drop_on_overflow is None:
            self.drop_on_overflow = not self.is_video_file
        else:
            self.drop_on_overflow = bool(drop_on_overflow)

        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.buffer_size = buffer_size

        self.cap = cv2.VideoCapture(self.device_id)
        if not self.is_video_file and self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, target_fps)

        self.actual_width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) if self.cap.isOpened() else width
        self.actual_height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) if self.cap.isOpened() else height
        self.actual_fps = self.cap.get(cv2.CAP_PROP_FPS) if self.cap.isOpened() else target_fps

        # Concurrency & statistics (RLock prevents recursive lock deadlocks)
        self._queue = queue.Queue(maxsize=buffer_size)
        self._stop_event = threading.Event()
        self._thread = None
        self._lock = threading.RLock()

        self._total_frames = 0
        self._dropped_frames = 0
        self._start_time_ns = None
        self._last_ts_ns = None

        logger.info(f"CameraCapture initialized for source '{source}'. "
                    f"Actual: {self.actual_width}x{self.actual_height}@{self.actual_fps}fps. "
                    f"Buffer: {buffer_size}, drop_on_overflow={self.drop_on_overflow}")

    @property
    def total_frames(self):
        with self._lock:
            return self._total_frames

    @property
    def dropped_frames(self):
        with self._lock:
            return self._dropped_frames

    @property
    def drop_rate(self):
        with self._lock:
            if self._total_frames > 0:
                return self._dropped_frames / self._total_frames
            return 0.0

    def probe_hardware_parameters(self) -> Dict[str, Any]:
        """Probe current exposure, focus, and white balance settings and support."""
        return probe_and_lock_camera_hardware(self.cap)

    def lock_hardware_parameters(
        self,
        exposure: Optional[float] = None,
        focus: Optional[float] = None,
        white_balance: Optional[float] = None
    ) -> Dict[str, Any]:
        """Attempt to lock hardware exposure, focus, and white balance settings."""
        return probe_and_lock_camera_hardware(self.cap, exposure, focus, white_balance)

    def start(self):
        """Start the background acquisition thread."""
        if not self.cap.isOpened():
            logger.error("Cannot start CameraCapture: video source is not opened.")
            return False
            
        if self._thread is not None and self._thread.is_alive():
            return True

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        return True

    def _worker(self):
        """Dedicated background thread for continuously fetching frames."""
        while not self._stop_event.is_set():
            ret, frame = self.cap.read()
            ts_ns = time.monotonic_ns()

            hw_t_ms = None
            if ret and frame is not None:
                try:
                    pos_msec = self.cap.get(cv2.CAP_PROP_POS_MSEC)
                    if pos_msec is not None and pos_msec >= 0:
                        hw_t_ms = float(pos_msec)
                except Exception:
                    hw_t_ms = None

            if not ret or frame is None:
                # End of stream or capture failure
                self._stop_event.set()
                # Put a terminal sentinel so read() unblocks immediately
                try:
                    self._queue.put((False, None, ts_ns, None), timeout=0.1)
                except queue.Full:
                    pass
                break

            with self._lock:
                self._total_frames += 1
                if self._start_time_ns is None:
                    self._start_time_ns = ts_ns
                self._last_ts_ns = ts_ns

            item = (True, frame, ts_ns, hw_t_ms)

            if self.drop_on_overflow:
                if self._queue.full():
                    try:
                        self._queue.get_nowait()
                        with self._lock:
                            self._dropped_frames += 1
                    except queue.Empty:
                        pass
                try:
                    self._queue.put(item, timeout=0.01)
                except queue.Full:
                    with self._lock:
                        self._dropped_frames += 1
            else:
                # Blocking queue put for offline video files
                pushed = False
                while not self._stop_event.is_set():
                    try:
                        self._queue.put(item, timeout=0.02)
                        pushed = True
                        break
                    except queue.Full:
                        continue
                if not pushed:
                    break

    def read_frame(self, timeout=1.0, return_hw_ts=False):
        """
        Reads a frame along with its nanosecond monotonic timestamp.
        If return_hw_ts is True, also returns the hardware timestamp in milliseconds.
        Returns:
            If return_hw_ts=False: (ret: bool, frame: np.ndarray, timestamp_ns: int)
            If return_hw_ts=True:  (ret: bool, frame: np.ndarray, timestamp_ns: int, hw_timestamp_ms: Optional[float])
        """
        if (self._thread is None or not self._thread.is_alive()) and self._queue.empty():
            if return_hw_ts:
                return False, None, 0, None
            return False, None, 0

        try:
            item = self._queue.get(timeout=timeout)
            if len(item) == 4:
                ret, frame, ts_ns, hw_t_ms = item
            else:
                ret, frame, ts_ns = item
                hw_t_ms = None

            if return_hw_ts:
                return ret, frame, ts_ns, hw_t_ms
            return ret, frame, ts_ns
        except queue.Empty:
            if return_hw_ts:
                return False, None, 0, None
            return False, None, 0

    def read_frame_with_hw_ts(self, timeout=1.0) -> Tuple[bool, Optional[Any], int, Optional[float]]:
        """
        Reads a frame with both monotonic nanosecond timestamp and hardware timestamp in milliseconds.
        Returns: (ret, frame, sys_ts_ns, hw_t_ms)
        """
        return self.read_frame(timeout=timeout, return_hw_ts=True)

    def read(self, timeout=1.0):
        """
        Standard cv2-compatible read method.
        Returns: (ret: bool, frame: np.ndarray)
        """
        ret, frame, _ = self.read_frame(timeout=timeout)
        return ret, frame

    def get_fps_stats(self):
        """Calculates effective captured FPS from monotonic nanosecond clock."""
        with self._lock:
            if self._start_time_ns is None:
                return 0.0
            elapsed_s = (time.monotonic_ns() - self._start_time_ns) / 1e9
            if elapsed_s > 0:
                return self._total_frames / elapsed_s
            return 0.0

    def get_stats(self):
        """Returns capture performance and drop statistics dictionary."""
        with self._lock:
            total = self._total_frames
            dropped = self._dropped_frames
            rate = dropped / total if total > 0 else 0.0
            fps = self.get_fps_stats()
            return {
                "total_frames": total,
                "dropped_frames": dropped,
                "drop_rate": rate,
                "fps": fps,
                "actual_fps": self.actual_fps,
                "resolution": (int(self.actual_width), int(self.actual_height))
            }

    def stop(self, timeout=2.0):
        """Signals stop event, waits for thread termination, and releases resources."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
            self._thread = None
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()

    def release(self):
        """Alias for stop()."""
        self.stop()

    def isOpened(self):
        return self.cap is not None and self.cap.isOpened()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    cam = CameraCapture(source=0)
    if cam.start():
        print("CameraCapture started. Press 'q' to quit.")
        while True:
            ret, frame, ts, hw_ts = cam.read_frame_with_hw_ts()
            if not ret or frame is None:
                break
            fps = cam.get_fps_stats()
            cv2.putText(frame, f"FPS: {fps:.2f} Drops: {cam.dropped_frames} HW_ts: {hw_ts}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Camera Capture Test", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        cam.stop()
        cv2.destroyAllWindows()
    else:
        print("Could not open camera 0.")
