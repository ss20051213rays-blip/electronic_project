#!/usr/bin/env python3
"""
Interactive Camera Intrinsic Calibration Image Capture Tool.

Features:
- Opens specified camera (default index 0: LRCP V720P) at 1280x720.
- Real-time chessboard corner detection preview (with fast downscaled preview + full-res verification on save).
- Displays a live coverage overlay of previously captured corners so you can evenly cover center, edges, and corners.
- Saves clean raw PNG frames (no overlay drawings) to EE318_Tennis_Trajectory/data/calibration_images/.

Controls:
  SPACE / s : Save current frame (only if chessboard corners are detected cleanly at full resolution)
  d         : Delete the most recently saved frame
  q / ESC   : Quit capture
"""

import argparse
import os
import sys
import time
from pathlib import Path
import cv2
import numpy as np


def detect_corners_fast(gray: np.ndarray, pattern_size: tuple[int, int]):
    """Fast corner detection for smooth live preview (downscaled 0.5x)."""
    small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FAST_CHECK
    )
    ret, corners = cv2.findChessboardCorners(small, pattern_size, flags)
    if ret and corners is not None:
        return True, corners * 2.0
    return False, None


def detect_corners_full(gray: np.ndarray, pattern_size: tuple[int, int]):
    """Accurate full-resolution corner detection with SB fallback."""
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    ret, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if ret and corners is not None:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        return True, corners

    # Fallback to Sector-Based detector (more robust against mild glare)
    if hasattr(cv2, "findChessboardCornersSB"):
        ret_sb, corners_sb = cv2.findChessboardCornersSB(gray, pattern_size, None)
        if ret_sb and corners_sb is not None:
            return True, corners_sb

    return False, None


def main():
    parser = argparse.ArgumentParser(description="Interactive chessboard calibration image capture")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0 for LRCP V720P)")
    parser.add_argument("--width", type=int, default=1280, help="Frame width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Frame height (default: 720)")
    parser.add_argument("--fps", type=int, default=120, help="Requested FPS (default: 120)")
    parser.add_argument("--chessboard", type=str, default="8,5", help="Inner corners cols,rows (default: 8,5)")
    parser.add_argument(
        "--out_dir",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "data" / "calibration_images"),
        help="Output directory for calibration images",
    )
    parser.add_argument("--target_count", type=int, default=25, help="Recommended number of images (default: 25)")
    args = parser.parse_args()

    cols, rows = map(int, args.chessboard.split(","))
    pattern_size = (cols, rows)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Count any existing calibration images
    existing = sorted(out_dir.glob("calib_*.png"))
    saved_files: list[Path] = list(existing)
    saved_hulls: list[np.ndarray] = []

    # Open camera (AVFoundation on macOS)
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        print(f"Error: Failed to open camera index {args.camera}")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Camera {args.camera} opened: {actual_w}x{actual_h} @ {actual_fps:.1f} FPS")
    print(f"Chessboard inner corners: {cols}x{rows}")
    print(f"Saving images to: {out_dir}")
    print("Controls: [SPACE / s] Capture | [d] Delete last | [q / ESC] Quit")

    win_name = f"Intrinsic Calibration Capture ({actual_w}x{actual_h}) - SPACE to save, Q to quit"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, min(actual_w, 1280), min(actual_h, 720))

    flash_until = 0.0
    status_msg = "Hold checkerboard steady. Press SPACE when corners turn colorful."
    status_color = (255, 255, 255)
    status_until = 0.0

    next_idx = 1
    if saved_files:
        # Continue numbering after highest existing index
        nums = []
        for p in saved_files:
            try:
                nums.append(int(p.stem.split("_")[-1]))
            except ValueError:
                pass
        if nums:
            next_idx = max(nums) + 1

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Warning: Failed to read frame from camera.")
                time.sleep(0.01)
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            found, preview_corners = detect_corners_fast(gray, pattern_size)

            vis = frame.copy()

            # Draw subtle green polygons showing areas already covered by saved frames
            if saved_hulls:
                overlay = vis.copy()
                for hull in saved_hulls:
                    cv2.fillConvexPoly(overlay, hull, (0, 200, 0))
                    cv2.polylines(vis, [hull], True, (0, 180, 0), 1, cv2.LINE_AA)
                cv2.addWeighted(overlay, 0.12, vis, 0.88, 0, vis)

            if found and preview_corners is not None:
                cv2.drawChessboardCorners(vis, pattern_size, preview_corners, found)
                badge_text = "DETECTED - Press SPACE to capture"
                badge_color = (0, 220, 0)
            else:
                badge_text = "Searching chessboard (8x5 inner corners)..."
                badge_color = (0, 165, 255)

            # Flash green border right after a successful capture
            now = time.time()
            if now < flash_until:
                cv2.rectangle(vis, (0, 0), (vis.shape[1] - 1, vis.shape[0] - 1), (0, 255, 0), 14)

            # Top HUD bar
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 76), (20, 20, 20), -1)
            cv2.putText(
                vis,
                f"Saved: {len(saved_files)} / {args.target_count}   |   Res: {actual_w}x{actual_h}   |   Pattern: {cols}x{rows}",
                (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                vis,
                badge_text,
                (16, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.68,
                badge_color,
                2,
                cv2.LINE_AA,
            )

            # Bottom status bar
            cv2.rectangle(vis, (0, vis.shape[0] - 38), (vis.shape[1], vis.shape[0]), (20, 20, 20), -1)
            msg = status_msg if now < status_until else "SPACE: Save | D: Undo last | Q/ESC: Quit   (Cover center, 4 corners, edges & tilt angles)"
            col = status_color if now < status_until else (210, 210, 210)
            cv2.putText(
                vis,
                msg,
                (16, vis.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                col,
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(win_name, vis)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):  # q or ESC
                break
            elif key in (ord(" "), ord("s")):
                ok_full, full_corners = detect_corners_full(gray, pattern_size)
                if ok_full and full_corners is not None:
                    fname = out_dir / f"calib_{next_idx:03d}.png"
                    cv2.imwrite(str(fname), frame)
                    saved_files.append(fname)
                    hull = cv2.convexHull(full_corners.reshape(-1, 2).astype(np.int32))
                    saved_hulls.append(hull)
                    next_idx += 1
                    flash_until = time.time() + 0.25
                    status_msg = f"Saved {fname.name} ({len(saved_files)} total)!"
                    status_color = (0, 255, 120)
                    status_until = time.time() + 2.0
                    print(f"[{len(saved_files):02d}] Saved {fname}")
                else:
                    status_msg = "Rejected: Full-res corners not clear enough (reduce glare/motion blur and retry)"
                    status_color = (0, 80, 255)
                    status_until = time.time() + 2.5
                    print("Capture rejected: full-resolution corner detection failed.")
            elif key == ord("d"):
                if saved_files:
                    last = saved_files.pop()
                    if last.exists():
                        last.unlink()
                    if saved_hulls:
                        saved_hulls.pop()
                    status_msg = f"Deleted {last.name} ({len(saved_files)} remaining)"
                    status_color = (0, 200, 255)
                    status_until = time.time() + 2.0
                    print(f"Deleted {last}")
                else:
                    status_msg = "No saved images to delete."
                    status_color = (0, 200, 255)
                    status_until = time.time() + 1.5
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"\nCapture finished. Total saved images: {len(saved_files)} in {out_dir}")


if __name__ == "__main__":
    main()
