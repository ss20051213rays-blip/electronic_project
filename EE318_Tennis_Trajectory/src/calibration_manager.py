import json
import os
from pathlib import Path
import numpy as np

class CalibrationManager:
    def __init__(self, config_dir="config"):
        self.calib_file = Path(config_dir) / "camera_calib.json"
        self.layout_file = Path(config_dir) / "field_layout.json"
        
        # Ensure config directory exists
        self.calib_file.parent.mkdir(parents=True, exist_ok=True)
        
    def load_intrinsics(self):
        if not self.calib_file.exists():
            return None, None, None
        
        with open(self.calib_file, 'r') as f:
            data = json.load(f)
            
        intr = data.get("intrinsics")
        if not intr:
            return None, None, None
            
        camera_matrix = np.array(intr["camera_matrix"], dtype=np.float64)
        dist_coeffs = np.array(intr["dist_coeffs"], dtype=np.float64)
        resolution = tuple(intr["resolution"])
        
        return camera_matrix, dist_coeffs, resolution

    def save_intrinsics(self, camera_matrix, dist_coeffs, resolution, rms_error):
        data = {}
        if self.calib_file.exists():
            with open(self.calib_file, 'r') as f:
                data = json.load(f)
                
        data["intrinsics"] = {
            "camera_matrix": camera_matrix.tolist(),
            "dist_coeffs": dist_coeffs.tolist(),
            "resolution": resolution,
            "rms_error": float(rms_error)
        }
        
        with open(self.calib_file, 'w') as f:
            json.dump(data, f, indent=4)

    def load_extrinsic(self):
        """Loads the current valid extrinsic parameters. Returns (rvec, tvec, session_id)"""
        if not self.calib_file.exists():
            return None, None, None
            
        with open(self.calib_file, 'r') as f:
            data = json.load(f)
            
        ext = data.get("extrinsic_current")
        if not ext or not ext.get("valid", False):
            return None, None, None
            
        rvec = np.array(ext["rvec"], dtype=np.float64)
        tvec = np.array(ext["tvec"], dtype=np.float64)
        return rvec, tvec, ext["session_id"]

    def save_extrinsic(self, session_id, rvec, tvec, reproj_error, is_valid=True):
        data = {}
        if self.calib_file.exists():
            with open(self.calib_file, 'r') as f:
                data = json.load(f)
                
        current = {
            "session_id": session_id,
            "rvec": rvec.tolist(),
            "tvec": tvec.tolist(),
            "reproj_error": float(reproj_error),
            "valid": is_valid
        }
        
        # Archive old one if exists
        old_current = data.get("extrinsic_current")
        if old_current:
            if "extrinsic_history" not in data:
                data["extrinsic_history"] = []
            data["extrinsic_history"].append(old_current)
            
        data["extrinsic_current"] = current
        
        with open(self.calib_file, 'w') as f:
            json.dump(data, f, indent=4)

    def invalidate_extrinsic(self):
        """Mark current extrinsic as invalid."""
        if not self.calib_file.exists():
            return
            
        with open(self.calib_file, 'r') as f:
            data = json.load(f)
            
        if "extrinsic_current" in data:
            data["extrinsic_current"]["valid"] = False
            
        with open(self.calib_file, 'w') as f:
            json.dump(data, f, indent=4)

    def load_field_layout(self):
        """Returns a dict of aruco_id -> np.array([x, y, z])"""
        if not self.layout_file.exists():
            print(f"Warning: Field layout {self.layout_file} not found.")
            return {}
            
        with open(self.layout_file, 'r') as f:
            layout = json.load(f)
            
        markers = {}
        for item in layout.get("markers", []):
            markers[item["id"]] = np.array(item["position_xyz"], dtype=np.float32)
        return markers

