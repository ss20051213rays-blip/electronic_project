"""
Unit tests for monochrome high-speed ball tracker (`src/mono_tracker.py`),
calibration capture helpers (`scripts/capture_calib_images.py`), and
per-image intrinsic calibration error persistence (`src/calibration_manager.py`).
"""

import json
import sys
from pathlib import Path
import cv2
import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
EE318_DIR = ROOT_DIR / "EE318_Tennis_Trajectory"
if str(EE318_DIR) not in sys.path:
    sys.path.insert(0, str(EE318_DIR))

from src.mono_tracker import MonoBallTracker, ParabolicKalman2D, detect_ball_candidates  # noqa: E402
from src.calibration_manager import CalibrationManager  # noqa: E402
from scripts.capture_calib_images import detect_corners_fast, detect_corners_full  # noqa: E402


def test_parabolic_kalman_2d_predict_and_update():
    kf = ParabolicKalman2D(dt=1.0 / 60.0)
    assert kf.predict(1.0 / 60.0) is None
    x0, y0 = kf.update(100.0, 200.0)
    assert kf.initialized
    assert np.isclose(x0, 100.0) and np.isclose(y0, 200.0)

    # Feed parabolic motion: x(k) = 100 + 10*k, y(k) = 200 + 5*k + 0.5*k^2
    for k in range(1, 8):
        pred = kf.predict(1.0 / 60.0)
        assert pred is not None
        meas_x = 100.0 + 10.0 * k
        meas_y = 200.0 + 5.0 * k + 0.5 * (k ** 2)
        est_x, est_y = kf.update(meas_x, meas_y)
        assert abs(est_x - meas_x) < 15.0
        assert abs(est_y - meas_y) < 15.0

    kf.reset()
    assert not kf.initialized


def test_detect_ball_candidates_supports_far_court_small_ball_and_excludes_person():
    gray = np.full((720, 1280), 40, dtype=np.uint8)
    fg = np.zeros((720, 1280), dtype=np.uint8)

    # Draw a far-court small ball (radius = 3 px -> area ~ 28 px^2) at (600, 300)
    cv2.circle(gray, (600, 300), 3, 220, -1)
    cv2.circle(fg, (600, 300), 3, 255, -1)

    cand = detect_ball_candidates(gray, fg, min_area=10.0, min_radius=1.8)
    assert cand is not None
    cx, cy, radius, *_ = cand
    assert abs(cx - 600.0) <= 1.5 and abs(cy - 300.0) <= 1.5
    assert 2.0 <= radius <= 5.0

    # Now add a large moving human silhouette (area > 8000) overlapping a small fragment at (200, 400)
    cv2.rectangle(fg, (150, 320), (260, 500), 255, -1)
    cv2.circle(gray, (200, 400), 6, 250, -1)
    # Candidate should still select the isolated ball at (600, 300) and ignore the person silhouette
    cand2 = detect_ball_candidates(gray, fg, min_area=10.0, max_area=6000.0, min_radius=1.8)
    assert cand2 is not None
    assert abs(cand2[0] - 600.0) <= 1.5


def test_mono_ball_tracker_rejects_stationary_flicker_and_tracks_moving_ball():
    tracker = MonoBallTracker(confirm_frames=3, max_coast=3, min_confirm_travel=6.0, min_segment_span=20.0)
    base = np.full((360, 640), 30, dtype=np.uint8)

    # 1. Warmup frames (first 20 frames)
    for _ in range(20):
        x, y, r, state, _ = tracker.process_frame(base)
        assert state == "WARMUP"

    # 2. Stationary flickering dot at (100, 100) for 5 frames -> must NOT lock due to min_confirm_travel
    for _ in range(5):
        f_flicker = base.copy()
        cv2.circle(f_flicker, (100, 100), 6, 230, -1)
        _, _, _, state, _ = tracker.process_frame(f_flicker)
        assert state == "SEARCHING"
        assert not tracker.locked

    # 3. Real moving ball across 8 frames -> should confirm and transition to LOCKED, then COAST on occlusion
    locked_frames = 0
    for k in range(8):
        f_move = base.copy()
        bx = 150 + k * 18
        by = int(120 + k * 6 + 0.5 * k * k)
        cv2.circle(f_move, (bx, by), 7, 240, -1)
        x, y, r, state, _ = tracker.process_frame(f_move)
        if state == "LOCKED":
            locked_frames += 1
            assert x is not None and y is not None
    assert locked_frames >= 5

    # 4. Occlude ball for 2 frames -> should enter COAST, then after max_coast return to SEARCHING and store segment
    _, _, _, st_coast, _ = tracker.process_frame(base)
    assert st_coast == "COAST"
    for _ in range(5):
        tracker.process_frame(base)
    assert not tracker.locked
    segs = tracker.get_all_segments()
    assert len(segs) == 1
    assert len(segs[0]) >= 5


def test_save_intrinsics_persists_per_image_errors(tmp_path):
    cm = CalibrationManager(config_dir=str(tmp_path))
    mtx = np.array([[900.0, 0.0, 640.0], [0.0, 892.0, 360.0], [0.0, 0.0, 1.0]])
    dist = np.zeros((1, 5))
    per_img = {"calib_001.png": 0.312, "calib_002.png": 0.405}
    cm.save_intrinsics(mtx, dist, (1280, 720), 0.361, per_image_errors=per_img)

    raw = json.loads((tmp_path / "camera_calib.json").read_text())
    assert "per_image_errors" in raw["intrinsics"]
    assert np.isclose(raw["intrinsics"]["per_image_errors"]["calib_001.png"], 0.312)


def test_capture_calib_images_corner_detectors_on_synthetic_board():
    # Generate a clean synthetic 9x6 squares (8x5 inner corners) checkerboard image
    sq = 40
    board = np.full((6 * sq + 80, 9 * sq + 80), 255, dtype=np.uint8)
    for r in range(6):
        for c in range(9):
            if (r + c) % 2 == 0:
                y0, x0 = 40 + r * sq, 40 + c * sq
                board[y0 : y0 + sq, x0 : x0 + sq] = 0

    ok_fast, corners_fast = detect_corners_fast(board, (8, 5))
    ok_full, corners_full = detect_corners_full(board, (8, 5))
    assert ok_fast and corners_fast is not None and len(corners_fast) == 40
    assert ok_full and corners_full is not None and len(corners_full) == 40
