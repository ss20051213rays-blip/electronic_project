import json
import os
import tempfile
import logging
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)


def compute_marker_corners(center_world_m, size_m, yaw_rad=0.0):
    """
    Compute 4 corners of an ArUco marker in world coordinates.
    Marker lies in the horizontal ground plane (X-Z, Y=Yc),
    arranged in OpenCV standard clockwise order:
      Corner 0: Top-Left     [-s/2, 0, -s/2]
      Corner 1: Top-Right    [+s/2, 0, -s/2]
      Corner 2: Bottom-Right [+s/2, 0, +s/2]
      Corner 3: Bottom-Left  [-s/2, 0, +s/2]
    Rotated around the vertical Y-axis by yaw_rad (radians).
    """
    xc = float(center_world_m[0])
    yc = float(center_world_m[1])
    zc = float(center_world_m[2])
    h = float(size_m) / 2.0
    c = float(np.cos(yaw_rad))
    s = float(np.sin(yaw_rad))

    # 4 local 2D offsets in X-Z plane
    local_offsets = np.array([
        [-h, -h],
        [h, -h],
        [h, h],
        [-h, h]
    ], dtype=np.float32)

    # 2D planar rotation: x' = x*cos - z*sin, z' = x*sin + z*cos
    rot_x = local_offsets[:, 0] * c - local_offsets[:, 1] * s
    rot_z = local_offsets[:, 0] * s + local_offsets[:, 1] * c

    return np.stack([
        xc + rot_x,
        np.full(4, yc, dtype=np.float32),
        zc + rot_z
    ], axis=1)


class MarkerSpec(dict):
    """
    Dictionary-compatible container for ArUco marker geometry and metadata.
    Supports both dict indexing (spec['center_world_m']) and attribute access (spec.center_world_m).
    """
    def __init__(self, marker_id, center_world_m, size_m=0.12, yaw_rad=0.0):
        super().__init__()
        self['id'] = int(marker_id)
        center = np.asarray(center_world_m, dtype=np.float32)
        self['center_world_m'] = center
        self['position_xyz'] = center  # backward compatibility
        self['size_m'] = float(size_m)
        self['yaw_rad'] = float(yaw_rad)
        self['corners_world_m'] = compute_marker_corners(center, float(size_m), float(yaw_rad))

    @property
    def id(self):
        return self['id']

    @property
    def center_world_m(self):
        return self['center_world_m']

    @property
    def size_m(self):
        return self['size_m']

    @property
    def yaw_rad(self):
        return self['yaw_rad']

    @property
    def corners_world_m(self):
        return self['corners_world_m']


class CalibrationManager:
    def __init__(self, config_dir="config"):
        config_path = Path(config_dir)
        # If relative path does not exist in current directory, check relative to repo
        if not config_path.is_absolute() and not config_path.exists():
            alt_path = Path(__file__).resolve().parent.parent / config_dir
            if alt_path.exists():
                config_path = alt_path

        self.config_dir = config_path
        self.calib_file = self.config_dir / "camera_calib.json"
        self.layout_file = self.config_dir / "field_layout.json"
        
        # Ensure config directory exists
        self.config_dir.mkdir(parents=True, exist_ok=True)

    def _atomic_write_json(self, filepath: Path, data: dict):
        """
        Atomically write JSON data using NamedTemporaryFile in the target directory
        followed by os.replace, ensuring power-cut/crash resilience.
        """
        filepath.parent.mkdir(parents=True, exist_ok=True)
        temp_file = tempfile.NamedTemporaryFile(
            mode='w',
            dir=str(filepath.parent),
            delete=False,
            prefix=f".{filepath.name}.",
            suffix=".tmp"
        )
        temp_path = Path(temp_file.name)
        try:
            json.dump(data, temp_file, indent=4)
            temp_file.flush()
            os.fsync(temp_file.fileno())
            temp_file.close()
            os.replace(temp_path, filepath)
        except Exception:
            temp_file.close()
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass
            raise

    def load_intrinsics(self):
        if not self.calib_file.exists():
            return None, None, None
        
        try:
            with open(self.calib_file, 'r') as f:
                content = f.read().strip()
                if not content:
                    return None, None, None
                data = json.loads(content)
        except (json.JSONDecodeError, OSError):
            return None, None, None
            
        intr = data.get("intrinsics")
        if not intr:
            return None, None, None
            
        camera_matrix = np.array(intr["camera_matrix"], dtype=np.float64)
        dist_coeffs = np.array(intr["dist_coeffs"], dtype=np.float64)
        resolution = tuple(intr["resolution"])
        
        return camera_matrix, dist_coeffs, resolution

    def save_intrinsics(self, camera_matrix, dist_coeffs, resolution, rms_error, per_image_errors=None):
        data = {}
        if self.calib_file.exists():
            try:
                with open(self.calib_file, 'r') as f:
                    content = f.read().strip()
                    if content:
                        data = json.loads(content)
            except (json.JSONDecodeError, OSError):
                data = {}
                
        intr_dict = {
            "camera_matrix": np.asarray(camera_matrix, dtype=np.float64).tolist(),
            "dist_coeffs": np.asarray(dist_coeffs, dtype=np.float64).tolist(),
            "resolution": list(resolution),
            "rms_error": float(rms_error)
        }
        if per_image_errors is not None:
            intr_dict["per_image_errors"] = {str(k): float(v) for k, v in per_image_errors.items()}
        data["intrinsics"] = intr_dict
        
        self._atomic_write_json(self.calib_file, data)

    def load_extrinsic(self):
        """Loads the current valid extrinsic parameters. Returns (rvec, tvec, session_id)"""
        if not self.calib_file.exists():
            return None, None, None
            
        try:
            with open(self.calib_file, 'r') as f:
                content = f.read().strip()
                if not content:
                    return None, None, None
                data = json.loads(content)
        except (json.JSONDecodeError, OSError):
            return None, None, None
            
        ext = data.get("extrinsic_current")
        if not ext or not ext.get("valid", False):
            return None, None, None
            
        rvec = np.array(ext["rvec"], dtype=np.float64)
        tvec = np.array(ext["tvec"], dtype=np.float64)
        return rvec, tvec, ext["session_id"]

    def save_extrinsic(self, session_id, rvec, tvec, reproj_error, is_valid=True):
        data = {}
        if self.calib_file.exists():
            try:
                with open(self.calib_file, 'r') as f:
                    content = f.read().strip()
                    if content:
                        data = json.loads(content)
            except (json.JSONDecodeError, OSError):
                data = {}
                
        current = {
            "session_id": session_id,
            "rvec": np.asarray(rvec, dtype=np.float64).tolist(),
            "tvec": np.asarray(tvec, dtype=np.float64).tolist(),
            "reproj_error": float(reproj_error),
            "valid": bool(is_valid)
        }
        
        # Archive old one if exists
        old_current = data.get("extrinsic_current")
        if old_current:
            if "extrinsic_history" not in data:
                data["extrinsic_history"] = []
            data["extrinsic_history"].append(old_current)
            
        data["extrinsic_current"] = current
        
        self._atomic_write_json(self.calib_file, data)

    def invalidate_extrinsic(self):
        """Mark current extrinsic as invalid."""
        if not self.calib_file.exists():
            return
            
        try:
            with open(self.calib_file, 'r') as f:
                content = f.read().strip()
                if not content:
                    return
                data = json.loads(content)
        except (json.JSONDecodeError, OSError):
            return
            
        if "extrinsic_current" in data:
            data["extrinsic_current"]["valid"] = False
            
        self._atomic_write_json(self.calib_file, data)

    def load_field_layout(self):
        """
        Loads field layout from field_layout.json.
        Returns a dict of aruco_id -> MarkerSpec (dict-like with size_m, center_world_m, corners_world_m).
        """
        if not self.layout_file.exists():
            logger.warning(f"Field layout {self.layout_file} not found.")
            return {}
            
        with open(self.layout_file, 'r') as f:
            layout = json.load(f)
            
        markers = {}
        for item in layout.get("markers", []):
            marker_id = int(item["id"])
            # Support both center_world_m (standard) and position_xyz (legacy fallback)
            if "center_world_m" in item:
                center = item["center_world_m"]
            elif "position_xyz" in item:
                center = item["position_xyz"]
            else:
                center = [0.0, 0.0, 0.0]
                
            size_m = float(item.get("size_m", 0.12))
            # Support optional orientation: yaw_rad or yaw_deg
            if "yaw_rad" in item:
                yaw_rad = float(item["yaw_rad"])
            elif "yaw_deg" in item:
                yaw_rad = float(np.deg2rad(float(item["yaw_deg"])))
            else:
                yaw_rad = 0.0

            markers[marker_id] = MarkerSpec(marker_id, center, size_m, yaw_rad=yaw_rad)
            
        return markers
