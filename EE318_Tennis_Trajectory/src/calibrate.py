import argparse
import cv2
import numpy as np
import glob
import os
import uuid
from pathlib import Path
from src.calibration_manager import CalibrationManager

def calibrate_intrinsic(image_dir, chessboard_size, square_size):
    """
    Calibrate camera intrinsics using chessboard images.
    chessboard_size: tuple (cols, rows) of inner corners.
    """
    # termination criteria for sub-pixel accuracy
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    # prepare object points, like (0,0,0), (1,0,0), (2,0,0) ....,(6,5,0)
    objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
    objp *= square_size

    objpoints = [] # 3d point in real world space
    imgpoints = [] # 2d points in image plane

    images = glob.glob(f'{image_dir}/*.jpg') + glob.glob(f'{image_dir}/*.png')
    if not images:
        print(f"Error: No images found in {image_dir}")
        return

    print(f"Found {len(images)} images for intrinsic calibration.")
    img_shape = None

    for fname in images:
        img = cv2.imread(fname)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_shape is None:
            img_shape = gray.shape[::-1] # (width, height)

        ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)
        if ret:
            objpoints.append(objp)
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            imgpoints.append(corners2)
        else:
            print(f"Warning: Chessboard not found in {fname}")

    if not objpoints:
        print("Error: Could not find chessboard in any images.")
        return

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_shape, None, None)
    
    manager = CalibrationManager()
    manager.save_intrinsics(mtx, dist, img_shape, ret)
    print(f"Intrinsic calibration successful! RMS error: {ret:.4f}")
    print("Intrinsics saved to config/camera_calib.json")


def calibrate_extrinsic(image_path_or_cam_index):
    """
    Estimate extrinsic parameters (R, t) from ArUco markers.
    """
    manager = CalibrationManager()
    mtx, dist, _ = manager.load_intrinsics()
    
    if mtx is None:
        print("Error: Intrinsic calibration not found. Please run --mode intrinsic first.")
        return

    layout = manager.load_field_layout()
    if not layout:
        print("Error: Field layout not found or empty.")
        return

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

    # Read image or capture frame
    if str(image_path_or_cam_index).isdigit():
        cap = cv2.VideoCapture(int(image_path_or_cam_index))
        ret, frame = cap.read()
        cap.release()
        if not ret:
            print("Error: Failed to capture frame from camera.")
            return
    else:
        frame = cv2.imread(str(image_path_or_cam_index))
        if frame is None:
            print(f"Error: Failed to read image {image_path_or_cam_index}")
            return

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, rejected = detector.detectMarkers(gray)

    if ids is None:
        print("Error: No ArUco markers detected.")
        manager.invalidate_extrinsic()
        return

    obj_points = []
    img_points = []

    for i in range(len(ids)):
        marker_id = ids[i][0]
        if marker_id in layout:
            # We assume marker position in layout is the CENTER of the marker.
            # For accurate PnP, we should ideally use the 4 corners, but if layout only has center,
            # we can approximate using the center of the detected corners.
            # Real implementation should define marker corners in layout or marker size.
            center_2d = np.mean(corners[i][0], axis=0)
            center_3d = layout[marker_id]
            
            img_points.append(center_2d)
            obj_points.append(center_3d)

    if len(obj_points) < 4:
        print(f"Error: Not enough known markers detected (found {len(obj_points)}, need >= 4).")
        manager.invalidate_extrinsic()
        return

    obj_points = np.array(obj_points, dtype=np.float32)
    img_points = np.array(img_points, dtype=np.float32)

    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        obj_points, img_points, mtx, dist, 
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if success:
        # Calculate reprojection error
        projected_points, _ = cv2.projectPoints(obj_points, rvec, tvec, mtx, dist)
        error = cv2.norm(img_points, projected_points[:, 0, :], cv2.NORM_L2) / len(projected_points)
        
        session_id = f"session_{uuid.uuid4().hex[:8]}"
        manager.save_extrinsic(session_id, rvec, tvec, error)
        print(f"Extrinsic calibration successful! Session ID: {session_id}")
        print(f"Reprojection Error: {error:.4f} pixels")
    else:
        print("Error: solvePnPRansac failed.")
        manager.invalidate_extrinsic()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Camera Calibration Script")
    parser.add_argument("--mode", choices=["intrinsic", "extrinsic"], required=True, help="Calibration mode")
    parser.add_argument("--image_dir", type=str, default="data/calibration", help="Directory for intrinsic images")
    parser.add_argument("--chessboard", type=str, default="9,6", help="Chessboard inner corners cols,rows")
    parser.add_argument("--square_size", type=float, default=0.025, help="Chessboard square size in meters")
    parser.add_argument("--input", type=str, default="0", help="Camera index or image path for extrinsic calibration")

    args = parser.parse_args()

    if args.mode == "intrinsic":
        cols, rows = map(int, args.chessboard.split(","))
        calibrate_intrinsic(args.image_dir, (cols, rows), args.square_size)
    elif args.mode == "extrinsic":
        calibrate_extrinsic(args.input)

