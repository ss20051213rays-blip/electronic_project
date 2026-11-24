import argparse
import cv2
import numpy as np
import glob
import os
import uuid
import logging
from pathlib import Path

# Fallback for direct script execution vs module import
try:
    from src.calibration_manager import CalibrationManager
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.calibration_manager import CalibrationManager

logger = logging.getLogger(__name__)


def get_aruco_detector(dict_name="DICT_4X4_50"):
    """
    Create ArUco detector compatible with OpenCV 4.7+ and 5.0.
    """
    if isinstance(dict_name, str):
        dict_id = getattr(cv2.aruco, dict_name, cv2.aruco.DICT_4X4_50)
    else:
        dict_id = dict_name
        
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    parameters = cv2.aruco.DetectorParameters()
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)
        return detector, aruco_dict, parameters
    return None, aruco_dict, parameters


def detect_aruco_markers(gray, detector=None, aruco_dict=None, parameters=None):
    """
    Detect ArUco markers with unified output and flattened ids.
    Handles OpenCV 4.x and 5.0 return shapes.
    Returns: corners, ids (flattened 1D np.ndarray or None), rejected
    """
    if detector is not None:
        corners, ids, rejected = detector.detectMarkers(gray)
    elif hasattr(cv2.aruco, "ArucoDetector"):
        det = cv2.aruco.ArucoDetector(aruco_dict, parameters)
        corners, ids, rejected = det.detectMarkers(gray)
    else:
        corners, ids, rejected = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=parameters)

    if ids is not None and len(ids) > 0:
        ids = np.asarray(ids).flatten()
    else:
        ids = None
        
    return corners, ids, rejected


def check_non_collinear(centers_world, min_ratio=0.05):
    """
    Check whether marker centers in world coordinates are non-collinear and distinct.
    Centers are assumed to lie on or near the ground plane (X-Z).
    Uses SVD on centered coordinates to check the ratio of singular values.
    Returns standard Python bool.
    """
    pts = np.asarray(centers_world, dtype=np.float64)
    if len(pts) < 3:
        return False
    # Use horizontal ground plane (X-Z)
    xz = pts[:, [0, 2]]
    
    # Check for duplicate / coincident marker coordinates
    diffs = np.linalg.norm(xz[:, None, :] - xz[None, :, :], axis=-1)
    np.fill_diagonal(diffs, np.inf)
    if np.min(diffs) < 1e-4:
        logger.warning("Collinearity check rejected: Duplicate marker coordinates detected.")
        return False

    centered = xz - np.mean(xz, axis=0)
    _, s, _ = np.linalg.svd(centered)
    if len(s) < 2 or s[0] < 1e-9:
        return False
    ratio = float(s[1] / s[0])
    return bool(ratio >= min_ratio)


def calibrate_intrinsic(image_dir, chessboard_size, square_size, config_dir="config"):
    """
    Calibrate camera intrinsics using chessboard images.
    chessboard_size: tuple (cols, rows) of inner corners.
    """
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
    objp *= square_size

    objpoints = []
    imgpoints = []
    valid_names = []

    images = sorted(glob.glob(f'{image_dir}/*.jpg') + glob.glob(f'{image_dir}/*.png'))
    if not images:
        print(f"Error: No images found in {image_dir}")
        return False

    print(f"Found {len(images)} images for intrinsic calibration.")
    img_shape = None

    for fname in images:
        img = cv2.imread(fname)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_shape is None:
            img_shape = gray.shape[::-1]

        ret, corners = cv2.findChessboardCorners(
            gray, chessboard_size, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        if ret:
            objpoints.append(objp)
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            imgpoints.append(corners2)
            valid_names.append(os.path.basename(fname))
        elif hasattr(cv2, "findChessboardCornersSB"):
            ret_sb, corners_sb = cv2.findChessboardCornersSB(gray, chessboard_size, None)
            if ret_sb and corners_sb is not None:
                objpoints.append(objp)
                imgpoints.append(corners_sb)
                valid_names.append(os.path.basename(fname))
            else:
                print(f"Warning: Chessboard not found in {fname}")
        else:
            print(f"Warning: Chessboard not found in {fname}")

    if not objpoints:
        print("Error: Could not find chessboard in any images.")
        return False

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)

    per_image_errors = {}
    for name, op, ip, rv, tv in zip(valid_names, objpoints, imgpoints, rvecs, tvecs):
        proj, _ = cv2.projectPoints(op, rv, tv, mtx, dist)
        err = float(np.sqrt(np.mean(np.sum((ip.reshape(-1, 2) - proj.reshape(-1, 2)) ** 2, axis=1))))
        per_image_errors[name] = round(err, 6)

    manager = CalibrationManager(config_dir=config_dir)
    manager.save_intrinsics(mtx, dist, img_shape, ret, per_image_errors=per_image_errors)
    print(f"Intrinsic calibration successful! RMS error: {ret:.4f} (across {len(valid_names)}/{len(images)} images)")
    print("Intrinsics and per-image errors saved to config/camera_calib.json")
    return True


def calibrate_extrinsic(image_input, config_dir="config", min_markers=4, max_reproj_error=2.0,
                        min_cam_height=0.5, max_cam_height=5.0):
    """
    Estimate extrinsic parameters (R, t) from ArUco markers using 4 corners per marker.
    Applies RANSAC PnP + IPPE planar disambiguation + LM refinement,
    enforcing geometric health checks:
      1. At least 4 known non-collinear markers.
      2. Camera optical center above ground in plausible height range (0.5m <= Yw <= 5.0m).
      3. Reprojection error <= 2.0 px.

    image_input: image path (str/Path), camera index (int or str digit), or BGR np.ndarray frame.
    Returns: (success: bool, rvec, tvec, session_id)
    """
    manager = CalibrationManager(config_dir=config_dir)
    mtx, dist, _ = manager.load_intrinsics()
    
    if mtx is None:
        print("Error: Intrinsic calibration not found. Please run --mode intrinsic first.")
        manager.invalidate_extrinsic()
        return False, None, None, None

    layout = manager.load_field_layout()
    if not layout:
        print("Error: Field layout not found or empty.")
        manager.invalidate_extrinsic()
        return False, None, None, None

    # Load or extract frame
    if isinstance(image_input, np.ndarray):
        frame = image_input
    elif str(image_input).isdigit():
        cap = cv2.VideoCapture(int(image_input))
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            print(f"Error: Failed to capture frame from camera {image_input}.")
            manager.invalidate_extrinsic()
            return False, None, None, None
    else:
        frame = cv2.imread(str(image_input))
        if frame is None:
            print(f"Error: Failed to read image {image_input}")
            manager.invalidate_extrinsic()
            return False, None, None, None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Detect markers using unified OpenCV 4.7+ / 5.0 detector
    detector, aruco_dict, parameters = get_aruco_detector()
    corners, ids, rejected = detect_aruco_markers(gray, detector, aruco_dict, parameters)

    if ids is None or len(ids) == 0:
        print("Error: No ArUco markers detected. Safe fallback triggered.")
        manager.invalidate_extrinsic()
        return False, None, None, None

    # Collect 4-corner correspondences
    valid_marker_ids = []
    marker_centers_world = []
    all_obj_points = []
    all_img_points = []

    for i, marker_id in enumerate(ids):
        marker_id = int(marker_id)
        if marker_id in layout:
            spec = layout[marker_id]
            corners_3d = spec.corners_world_m  # (4, 3) in OpenCV clockwise order
            corners_2d = corners[i].reshape(4, 2)  # (4, 2)

            valid_marker_ids.append(marker_id)
            marker_centers_world.append(spec.center_world_m)
            for c3d, c2d in zip(corners_3d, corners_2d):
                all_obj_points.append(c3d)
                all_img_points.append(c2d)

    # Health check 1: Marker count
    if len(valid_marker_ids) < min_markers:
        print(f"Error: Not enough known markers detected (found {len(valid_marker_ids)}, need >= {min_markers}). Safe fallback triggered.")
        manager.invalidate_extrinsic()
        return False, None, None, None

    # Health check 2: Non-collinearity
    if not check_non_collinear(marker_centers_world):
        print("Error: Detected markers are collinear or nearly collinear. Geometric health check failed. Safe fallback triggered.")
        manager.invalidate_extrinsic()
        return False, None, None, None

    obj_points = np.ascontiguousarray(all_obj_points, dtype=np.float32)
    img_points = np.ascontiguousarray(all_img_points, dtype=np.float32)

    # Step 1: solvePnPRansac for outlier rejection
    ransac_success = False
    rvec_ransac, tvec_ransac, inliers = None, None, None
    for flag in [cv2.SOLVEPNP_AP3P, cv2.SOLVEPNP_P3P, cv2.SOLVEPNP_SQPNP]:
        try:
            ret, r_cand, t_cand, inl = cv2.solvePnPRansac(
                obj_points, img_points, mtx, dist,
                reprojectionError=4.0,
                flags=flag
            )
            if ret and inl is not None and len(inl) >= (min_markers * 3):
                ransac_success = True
                rvec_ransac, tvec_ransac, inliers = r_cand, t_cand, inl
                break
        except cv2.error:
            continue

    if not ransac_success or inliers is None or len(inliers) < 4:
        # Fallback to all points if RANSAC fails to sample
        inl_idx = np.arange(len(obj_points))
    else:
        inl_idx = inliers.flatten()

    pts_obj_inliers = obj_points[inl_idx]
    pts_img_inliers = img_points[inl_idx]

    # Step 2: Planar pose disambiguation using IPPE and candidate evaluation
    candidates = []
    if rvec_ransac is not None and tvec_ransac is not None:
        candidates.append((rvec_ransac, tvec_ransac))

    try:
        ret_ippe, r_ippe, t_ippe, _ = cv2.solvePnPGeneric(
            pts_obj_inliers, pts_img_inliers, mtx, dist, flags=cv2.SOLVEPNP_IPPE
        )
        if ret_ippe:
            for r_cand, t_cand in zip(r_ippe, t_ippe):
                candidates.append((r_cand, t_cand))
    except Exception as e:
        logger.debug(f"solvePnPGeneric IPPE fallback: {e}")

    try:
        ret_sqpnp, r_sq, t_sq = cv2.solvePnP(
            pts_obj_inliers, pts_img_inliers, mtx, dist, flags=cv2.SOLVEPNP_SQPNP
        )
        if ret_sqpnp:
            candidates.append((r_sq, t_sq))
    except Exception as e:
        logger.debug(f"solvePnP SQPNP fallback: {e}")

    best_r, best_t = None, None
    best_err = float('inf')

    for r_cand, t_cand in candidates:
        if r_cand is None or t_cand is None:
            continue
        R_c, _ = cv2.Rodrigues(r_cand)
        Cw_c = -R_c.T @ t_cand
        yw = float(Cw_c[1, 0])
        # Camera height sanity filter [min_cam_height, max_cam_height]
        if not (min_cam_height <= yw <= max_cam_height):
            continue
        proj, _ = cv2.projectPoints(pts_obj_inliers, r_cand, t_cand, mtx, dist)
        err = float(np.mean(np.linalg.norm(pts_img_inliers - proj.reshape(-1, 2), axis=1)))
        if err < best_err:
            best_err = err
            best_r, best_t = r_cand, t_cand

    if best_r is None or best_t is None:
        print(f"Error: No valid extrinsic pose candidate satisfied height constraint [{min_cam_height:.1f}, {max_cam_height:.1f}] m. Safe fallback triggered.")
        manager.invalidate_extrinsic()
        return False, None, None, None

    # Step 3: LM refinement on best candidate using inliers
    try:
        rvec_refined, tvec_refined = cv2.solvePnPRefineLM(
            pts_obj_inliers, pts_img_inliers, mtx, dist, best_r, best_t
        )
        best_r, best_t = rvec_refined, tvec_refined
    except Exception as e:
        logger.warning(f"solvePnPRefineLM refinement skipped: {e}")

    # Compute final reprojection error on inliers
    projected_points, _ = cv2.projectPoints(pts_obj_inliers, best_r, best_t, mtx, dist)
    errors = np.linalg.norm(pts_img_inliers - projected_points.reshape(-1, 2), axis=1)
    reproj_error = float(np.mean(errors))

    # Health check 3: Final optical center height Yw in [min_cam_height, max_cam_height]
    R_mat, _ = cv2.Rodrigues(best_r)
    Cw = -R_mat.T @ best_t
    camera_height_yw = float(Cw[1, 0])
    if not (min_cam_height <= camera_height_yw <= max_cam_height):
        print(f"Error: Camera optical center height Yw = {camera_height_yw:.4f} m is out of physical plausible range [{min_cam_height:.1f}, {max_cam_height:.1f}] m. Safe fallback triggered.")
        manager.invalidate_extrinsic()
        return False, None, None, None

    # Health check 4: Reprojection error <= threshold
    if reproj_error > max_reproj_error:
        print(f"Error: Reprojection error ({reproj_error:.4f} px) exceeds threshold {max_reproj_error:.1f} px. Safe fallback triggered.")
        manager.invalidate_extrinsic()
        return False, None, None, None

    session_id = f"session_{uuid.uuid4().hex[:8]}"
    manager.save_extrinsic(session_id, best_r, best_t, reproj_error, is_valid=True)
    print(f"Extrinsic calibration successful! Session ID: {session_id}")
    print(f"Camera optical center Cw: [{Cw[0,0]:.3f}, {Cw[1,0]:.3f}, {Cw[2,0]:.3f}] m (Yw = {camera_height_yw:.3f} m)")
    print(f"Reprojection Error: {reproj_error:.4f} pixels (threshold <= {max_reproj_error:.1f} px)")
    return True, best_r, best_t, session_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Camera Calibration Script")
    parser.add_argument("--mode", choices=["intrinsic", "extrinsic"], required=True, help="Calibration mode")
    parser.add_argument("--image_dir", type=str, default="data/calibration", help="Directory for intrinsic images")
    parser.add_argument("--chessboard", type=str, default="9,6", help="Chessboard inner corners cols,rows")
    parser.add_argument("--square_size", type=float, default=0.025, help="Chessboard square size in meters")
    parser.add_argument("--input", type=str, default="0", help="Camera index or image path for extrinsic calibration")
    parser.add_argument("--config_dir", type=str, default="config", help="Config directory")

    args = parser.parse_args()

    if args.mode == "intrinsic":
        cols, rows = map(int, args.chessboard.split(","))
        calibrate_intrinsic(args.image_dir, (cols, rows), args.square_size, config_dir=args.config_dir)
    elif args.mode == "extrinsic":
        calibrate_extrinsic(args.input, config_dir=args.config_dir)
