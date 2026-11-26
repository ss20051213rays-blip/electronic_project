"""
Stage 3 Independent Ground Verification Point (#V1) Checker (Gate G2-b).

Loads calibrated intrinsics and current valid extrinsics via CalibrationManager,
projects a clicked or supplied 2D pixel (u, v) of the independent ground target V1
onto the ground plane Y_w = 0 via CameraModel.pixel_to_ray + ray_ground_intersection,
and checks Gate G2-b thresholds:
  - 0.5 <= C_w.y <= 5.0 m
  - reprojection error <= 2.0 px
  - ground verification error < 5.0 cm
"""

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PROJ_ROOT = REPO_ROOT / "EE318_Tennis_Trajectory"
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from src.calibration_manager import CalibrationManager
from src.camera_geometry import CameraModel, ray_ground_intersection


def load_calib_metadata(calib_file: Path):
    """Read extrinsic reprojection error from camera_calib.json."""
    if not calib_file.exists():
        return None
    try:
        with open(calib_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        ext = data.get("extrinsic_current", {})
        return ext.get("reproj_error")
    except (json.JSONDecodeError, OSError):
        return None


def pick_pixel_interactively(image_input: str):
    """Capture a frame from camera or read image path and let user click V1 center."""
    if str(image_input).isdigit():
        cap = cv2.VideoCapture(int(image_input))
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            raise RuntimeError(f"Failed to capture frame from camera index {image_input}.")
    else:
        frame = cv2.imread(str(image_input))
        if frame is None:
            raise RuntimeError(f"Failed to read image: {image_input}")

    clicked = []
    win_name = "Stage 3 #V1 Verification - Click V1 Center (ENTER/SPACE confirm, ESC cancel)"
    display = frame.copy()

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.clear()
            clicked.append((float(x), float(y)))
            vis = frame.copy()
            cv2.drawMarker(vis, (x, y), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
            cv2.putText(
                vis,
                f"V1: ({x}, {y})",
                (x + 12, max(24, y - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow(win_name, vis)

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, on_mouse)
    cv2.imshow(win_name, display)

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32) and clicked:  # Enter or Space
            break
        if key == 27:  # ESC
            cv2.destroyAllWindows()
            raise RuntimeError("Interactive selection cancelled by user.")

    cv2.destroyAllWindows()
    return clicked[0]


def verify_ground_point(
    camera: CameraModel,
    pixel_uv,
    gt_xz,
    reproj_error=None,
    session_id=None,
    min_cam_height=0.5,
    max_cam_height=5.0,
    max_reproj_error=2.0,
    max_ground_err_cm=5.0,
):
    """Intersect viewing ray for pixel_uv with ground Y_w = 0 and check Gate G2-b."""
    u, v = float(pixel_uv[0]), float(pixel_uv[1])
    gt_x, gt_z = float(gt_xz[0]), float(gt_xz[1])

    ray = camera.pixel_to_ray(u, v)
    hit = ray_ground_intersection(ray.origin_world, ray.direction_world, ground_y=0.0)
    if hit is None:
        raise ValueError(
            f"Viewing ray for pixel ({u:.2f}, {v:.2f}) does not intersect ground Y_w=0 in front of camera."
        )

    est_x, est_y, est_z = float(hit[0]), float(hit[1]), float(hit[2])
    err_m = math.hypot(est_x - gt_x, est_z - gt_z)
    err_cm = err_m * 100.0
    cam_yw = float(camera.camera_center_world[1])

    height_ok = min_cam_height <= cam_yw <= max_cam_height
    reproj_ok = True if reproj_error is None else (float(reproj_error) <= max_reproj_error)
    ground_ok = err_cm < max_ground_err_cm
    passed = bool(height_ok and reproj_ok and ground_ok)

    return {
        "session_id": session_id,
        "camera_center_world_m": [float(c) for c in camera.camera_center_world],
        "camera_height_yw_m": cam_yw,
        "reproj_error_px": float(reproj_error) if reproj_error is not None else None,
        "pixel_uv": [u, v],
        "gt_world_xz_m": [gt_x, gt_z],
        "est_world_xyz_m": [est_x, est_y, est_z],
        "ground_error_m": err_m,
        "ground_error_cm": err_cm,
        "checks": {
            "height_in_range": height_ok,
            "reproj_ok": reproj_ok,
            "ground_err_lt_5cm": ground_ok,
        },
        "gate_g2b_passed": passed,
    }


def append_record(record_path: Path, position: str, result: dict):
    """Append verification result to JSON record file."""
    record_path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    if record_path.exists():
        try:
            with open(record_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, list):
                    records = loaded
        except (json.JSONDecodeError, OSError):
            records = []

    entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "position": position,
        **result,
    }
    records.append(entry)
    with open(record_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser(
        description="Verify Stage 3 extrinsic calibration on independent ground target #V1."
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default=str(PROJ_ROOT / "config"),
        help="Calibration config directory (default: EE318_Tennis_Trajectory/config)",
    )
    parser.add_argument(
        "--gt-xz",
        nargs=2,
        type=float,
        required=True,
        metavar=("X_GT", "Z_GT"),
        help="Measured ground world coordinates (X_w, Z_w) of #V1 in meters",
    )
    parser.add_argument(
        "--pixel",
        nargs=2,
        type=float,
        default=None,
        metavar=("U", "V"),
        help="Observed image pixel (u, v) of #V1 center. If omitted, interactively pick from --input.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="0",
        help="Camera index or image path used when --pixel is omitted (default: 0)",
    )
    parser.add_argument(
        "--position",
        type=str,
        default=None,
        help="Optional camera station label (e.g., A, B, C) to save record JSON",
    )
    parser.add_argument(
        "--record-json",
        type=str,
        default=str(PROJ_ROOT / "data" / "results" / "stage3_extrinsic_records.json"),
        help="Output JSON file for recorded positions",
    )
    args = parser.parse_args()

    manager = CalibrationManager(config_dir=args.config_dir)
    camera = CameraModel.from_calibration_manager(manager)
    _rvec, _tvec, session_id = manager.load_extrinsic()
    reproj_err = load_calib_metadata(manager.calib_file)

    if args.pixel is not None:
        pixel_uv = (float(args.pixel[0]), float(args.pixel[1]))
    else:
        pixel_uv = pick_pixel_interactively(args.input)

    result = verify_ground_point(
        camera=camera,
        pixel_uv=pixel_uv,
        gt_xz=args.gt_xz,
        reproj_error=reproj_err,
        session_id=session_id,
    )

    print("=== Stage 3 Extrinsic & #V1 Ground Verification ===")
    if args.position:
        print(f"Station         : {args.position}")
    print(f"Session ID      : {result['session_id']}")
    cw = result["camera_center_world_m"]
    print(f"Camera C_w (m)  : [{cw[0]:.3f}, {cw[1]:.3f}, {cw[2]:.3f}] (height Yw={result['camera_height_yw_m']:.3f} m)")
    if result["reproj_error_px"] is not None:
        print(f"Reproj Error    : {result['reproj_error_px']:.4f} px (<= 2.0 px: {result['checks']['reproj_ok']})")
    print(f"Observed Pixel  : ({result['pixel_uv'][0]:.2f}, {result['pixel_uv'][1]:.2f})")
    print(f"GT Ground (X,Z) : ({result['gt_world_xz_m'][0]:.4f}, {result['gt_world_xz_m'][1]:.4f}) m")
    est = result["est_world_xyz_m"]
    print(f"Est Ground (X,Z): ({est[0]:.4f}, {est[2]:.4f}) m")
    print(f"Ground Error    : {result['ground_error_cm']:.2f} cm (< 5.0 cm: {result['checks']['ground_err_lt_5cm']})")
    print(f"Gate G2-b       : {'PASS' if result['gate_g2b_passed'] else 'FAIL'}")

    if args.position:
        rec_path = Path(args.record_json)
        append_record(rec_path, args.position, result)
        print(f"Saved record to : {rec_path}")

    sys.exit(0 if result["gate_g2b_passed"] else 1)


if __name__ == "__main__":
    main()
