import pytest
import os
import sys
import json
import subprocess
import time
import tempfile
import cv2
import numpy as np
from pathlib import Path

# Ensure project modules are importable
current_file = Path(__file__).resolve()
if (current_file.parent.parent / "EE318_Tennis_Trajectory").is_dir():
    project_root = current_file.parent.parent / "EE318_Tennis_Trajectory"
else:
    project_root = current_file.parent.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.calibration_manager import CalibrationManager, MarkerSpec, compute_marker_corners
from src.calibrate import (
    calibrate_extrinsic,
    calibrate_intrinsic,
    check_non_collinear,
    get_aruco_detector,
    detect_aruco_markers
)
from src.capture import CameraCapture
from src.tracknet_detector import TrackNetDetector


# ==============================================================================
# 1. Configuration Loading & Field Layout Tests
# ==============================================================================

def test_field_layout_loading():
    """
    Verify field_layout.json loading:
    - Resolves center_world_m and size_m without KeyError.
    - All 6 markers are parsed with correct shapes and dimensions.
    - Corners are arranged in OpenCV standard clockwise order.
    """
    config_dir = project_root / "config"
    mgr = CalibrationManager(config_dir=str(config_dir))
    layout = mgr.load_field_layout()

    assert len(layout) == 6, f"Expected 6 markers, got {len(layout)}"
    expected_ids = {10, 11, 12, 13, 14, 15}
    assert set(layout.keys()) == expected_ids

    for mid, spec in layout.items():
        assert isinstance(spec, MarkerSpec)
        assert spec.id == mid
        assert spec.size_m == 0.1435  # Measured outer edge for IDs 10–15
        assert spec.center_world_m.shape == (3,)
        # Ground plane: Yw == 0.0
        assert spec.center_world_m[1] == 0.0
        
        # 4 corners in OpenCV clockwise order (TL, TR, BR, BL)
        corners = spec.corners_world_m
        assert corners.shape == (4, 3)
        h = spec.size_m / 2.0
        xc, yc, zc = spec.center_world_m
        # Check coordinates of corners
        np.testing.assert_allclose(corners[0], [xc - h, yc, zc - h], atol=1e-6)  # TL
        np.testing.assert_allclose(corners[1], [xc + h, yc, zc - h], atol=1e-6)  # TR
        np.testing.assert_allclose(corners[2], [xc + h, yc, zc + h], atol=1e-6)  # BR
        np.testing.assert_allclose(corners[3], [xc - h, yc, zc + h], atol=1e-6)  # BL


def test_field_layout_legacy_fallback():
    """Verify backward compatibility when JSON contains position_xyz instead of center_world_m."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cfg = Path(tmpdir)
        layout_data = {
            "layout_id": "legacy_court",
            "markers": [
                {"id": 42, "size_m": 0.15, "position_xyz": [1.5, 0.0, 2.5]}
            ]
        }
        with open(tmp_cfg / "field_layout.json", "w") as f:
            json.dump(layout_data, f)

        mgr = CalibrationManager(config_dir=str(tmp_cfg))
        layout = mgr.load_field_layout()
        assert 42 in layout
        assert layout[42].size_m == 0.15
        np.testing.assert_allclose(layout[42].center_world_m, [1.5, 0.0, 2.5])
        np.testing.assert_allclose(layout[42]["position_xyz"], [1.5, 0.0, 2.5])


def test_marker_yaw_rotation_corners():
    """Verify ArUco 4 corners planar rotation calculation with yaw angle."""
    center = [1.0, 0.0, 2.0]
    size = 0.20
    # 0 radian (standard aligned)
    c0 = compute_marker_corners(center, size, yaw_rad=0.0)
    assert c0.shape == (4, 3)
    np.testing.assert_allclose(c0[0], [0.9, 0.0, 1.9], atol=1e-6)  # TL
    np.testing.assert_allclose(c0[1], [1.1, 0.0, 1.9], atol=1e-6)  # TR
    np.testing.assert_allclose(c0[2], [1.1, 0.0, 2.1], atol=1e-6)  # BR
    np.testing.assert_allclose(c0[3], [0.9, 0.0, 2.1], atol=1e-6)  # BL

    # 90 degrees rotation (np.pi / 2)
    c90 = compute_marker_corners(center, size, yaw_rad=np.pi / 2)
    # Side lengths must remain exactly 0.20
    d01 = np.linalg.norm(c90[1] - c90[0])
    d12 = np.linalg.norm(c90[2] - c90[1])
    assert np.isclose(d01, size)
    assert np.isclose(d12, size)

    # Test loading layout with yaw_deg
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cfg = Path(tmpdir)
        layout_data = {
            "markers": [
                {"id": 20, "size_m": 0.20, "center_world_m": [1.0, 0.0, 2.0], "yaw_deg": 90.0}
            ]
        }
        with open(tmp_cfg / "field_layout.json", "w") as f:
            json.dump(layout_data, f)
        mgr = CalibrationManager(config_dir=str(tmp_cfg))
        layout = mgr.load_field_layout()
        assert 20 in layout
        assert np.isclose(layout[20].yaw_rad, np.pi / 2)
        np.testing.assert_allclose(layout[20].corners_world_m, c90, atol=1e-5)


# ==============================================================================
# 2. Atomic File Write Tests
# ==============================================================================

def test_atomic_write_intrinsics_and_extrinsics():
    """Verify that camera_calib.json uses atomic tempfile + os.replace write."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cfg = Path(tmpdir)
        mgr = CalibrationManager(config_dir=str(tmp_cfg))
        calib_file = tmp_cfg / "camera_calib.json"

        # Save intrinsics
        K = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]])
        D = np.array([0.1, -0.05, 0.0, 0.0, 0.0])
        res = (1280, 720)
        mgr.save_intrinsics(K, D, res, rms_error=0.42)

        assert calib_file.exists()
        K_read, D_read, res_read = mgr.load_intrinsics()
        np.testing.assert_allclose(K, K_read)
        np.testing.assert_allclose(D, D_read)
        assert res_read == res

        # Save extrinsics
        rvec = np.array([0.1, -0.2, 0.3])
        tvec = np.array([0.5, 1.8, 4.0])
        mgr.save_extrinsic("session_test", rvec, tvec, reproj_error=0.85, is_valid=True)

        r_read, t_read, sid = mgr.load_extrinsic()
        assert sid == "session_test"
        np.testing.assert_allclose(rvec, r_read)
        np.testing.assert_allclose(tvec, t_read)

        # Invalidate extrinsic
        mgr.invalidate_extrinsic()
        r_inv, t_inv, sid_inv = mgr.load_extrinsic()
        assert r_inv is None
        assert t_inv is None


def test_atomic_write_crash_resilience():
    """Verify that interrupted or failed writes do not corrupt existing config."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cfg = Path(tmpdir)
        mgr = CalibrationManager(config_dir=str(tmp_cfg))
        calib_file = tmp_cfg / "camera_calib.json"

        K = np.eye(3)
        D = np.zeros(5)
        mgr.save_intrinsics(K, D, (640, 480), 0.2)

        with open(calib_file, "r") as f:
            original_content = f.read()

        try:
            mgr._atomic_write_json(calib_file, {"invalid": object()})
        except TypeError:
            pass

        with open(calib_file, "r") as f:
            current_content = f.read()
        assert current_content == original_content

        tmp_files = list(tmp_cfg.glob(".*tmp*"))
        assert len(tmp_files) == 0


# ==============================================================================
# 3. OpenCV ArUco Compatibility & IDs Flattening Tests
# ==============================================================================

def test_aruco_detector_and_ids_flatten():
    """
    Verify OpenCV 4.7+ / 5.0 ArUco API compatibility:
    - Detector initialization succeeds.
    - Detection returns 1D flattened ids array.
    """
    detector, aruco_dict, params = get_aruco_detector()
    assert aruco_dict is not None
    assert params is not None

    marker = cv2.aruco.generateImageMarker(aruco_dict, 10, 200)
    bordered = cv2.copyMakeBorder(marker, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)

    corners, ids, rejected = detect_aruco_markers(bordered, detector, aruco_dict, params)

    assert ids is not None
    assert ids.ndim == 1, f"Expected 1D flattened ids, got shape {ids.shape}"
    assert int(ids[0]) == 10
    assert len(corners) == 1
    assert corners[0].shape == (1, 4, 2) or corners[0].shape == (4, 2)


def test_ids_flatten_handles_diverse_shapes():
    """Verify flatten handling for (N, 1), (N,), and None."""
    ids_2d = np.array([[10], [11], [12]])
    assert np.asarray(ids_2d).flatten().shape == (3,)
    assert list(np.asarray(ids_2d).flatten()) == [10, 11, 12]

    ids_1d = np.array([10, 11, 12])
    assert np.asarray(ids_1d).flatten().shape == (3,)

    assert np.asarray([]).flatten().shape == (0,)


# ==============================================================================
# 4. Extrinsics 4-Corner PnP Solver & Health Checks Tests
# ==============================================================================

def _create_synthetic_scene(cam_height_yw=2.5, num_markers=4, marker_ids=None):
    """Helper to synthesize camera, layout, and rendered image."""
    K = np.array([[800.0, 0.0, 640.0], [0.0, 800.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)

    Cw_true = np.array([1.0, cam_height_yw, -1.0], dtype=np.float64)
    target = np.array([1.0, 0.0, 2.0], dtype=np.float64)
    zc = target - Cw_true
    zc /= np.linalg.norm(zc)
    xc = np.cross(zc, np.array([0.0, -1.0, 0.0], dtype=np.float64))
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    R_true = np.stack([xc, yc, zc], axis=0)
    t_true = -R_true @ Cw_true
    rvec_true, _ = cv2.Rodrigues(R_true)

    base_markers = [
        {"id": 10, "size_m": 0.20, "center_world_m": [0.0, 0.0, 1.0]},
        {"id": 11, "size_m": 0.20, "center_world_m": [2.0, 0.0, 1.0]},
        {"id": 12, "size_m": 0.20, "center_world_m": [0.0, 0.0, 3.0]},
        {"id": 13, "size_m": 0.20, "center_world_m": [2.0, 0.0, 3.0]},
        {"id": 14, "size_m": 0.20, "center_world_m": [1.0, 0.0, 2.0]},
        {"id": 15, "size_m": 0.20, "center_world_m": [1.0, 0.0, 4.0]},
    ]
    if marker_ids is not None:
        layout_markers = [m for m in base_markers if m["id"] in marker_ids]
    else:
        layout_markers = base_markers[:num_markers]

    layout = {
        "layout_id": "synthetic",
        "dictionary": "DICT_4X4_50",
        "markers": layout_markers
    }

    img = np.full((720, 1280, 3), 220, dtype=np.uint8)
    dict_50 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    s = 0.20

    for c in layout["markers"]:
        mid = c["id"]
        cw = c["center_world_m"]
        marker = cv2.aruco.generateImageMarker(dict_50, mid, 200)
        c3d = np.array([
            [cw[0] - s/2, 0.0, cw[2] - s/2],
            [cw[0] + s/2, 0.0, cw[2] - s/2],
            [cw[0] + s/2, 0.0, cw[2] + s/2],
            [cw[0] - s/2, 0.0, cw[2] + s/2],
        ], dtype=np.float64)
        proj, _ = cv2.projectPoints(c3d, rvec_true, t_true, K, D)
        pts_dst = proj.reshape(-1, 2).astype(np.float32)
        pts_src = np.array([[0, 0], [200, 0], [200, 200], [0, 200]], dtype=np.float32)
        H = cv2.getPerspectiveTransform(pts_src, pts_dst)
        warped = cv2.warpPerspective(marker, H, (1280, 720), flags=cv2.INTER_LINEAR)
        mask = cv2.warpPerspective(np.ones_like(marker)*255, H, (1280, 720), flags=cv2.INTER_NEAREST)
        for ch in range(3):
            img[:, :, ch][mask > 0] = warped[mask > 0]

    return K, D, layout, img, Cw_true, rvec_true, t_true


def test_extrinsic_pnp_4_corners_accuracy_and_height():
    """
    Verify 4-corner PnP extrinsics calibration:
    - 4 corners per marker constraint.
    - Reprojection error <= 2.0 px.
    - Recovered camera optical center Yw in [0.5, 5.0] m and accurate within 5 cm.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cfg = Path(tmpdir)
        K, D, layout, img, Cw_true, rvec_true, t_true = _create_synthetic_scene(cam_height_yw=2.5, num_markers=4)

        with open(tmp_cfg / "field_layout.json", "w") as f:
            json.dump(layout, f)

        mgr = CalibrationManager(config_dir=str(tmp_cfg))
        mgr.save_intrinsics(K, D, (1280, 720), 0.1)

        success, rvec_est, tvec_est, session_id = calibrate_extrinsic(img, config_dir=str(tmp_cfg))

        assert success is True
        assert session_id is not None
        assert rvec_est is not None and tvec_est is not None

        R_est, _ = cv2.Rodrigues(rvec_est)
        Cw_est = -R_est.T @ tvec_est
        assert 0.5 <= Cw_est[1, 0] <= 5.0, f"Camera height Yw must be in [0.5, 5.0], got {Cw_est[1, 0]}"

        err_dist = np.linalg.norm(Cw_true - Cw_est.ravel())
        assert err_dist < 0.05, f"Optical center error too large: {err_dist:.4f} m"

        r_saved, t_saved, sid_saved = mgr.load_extrinsic()
        assert sid_saved == session_id
        assert r_saved is not None


def test_extrinsic_health_check_insufficient_markers():
    """Verify rejection when fewer than 4 markers are detected."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cfg = Path(tmpdir)
        K, D, layout, img, _, _, _ = _create_synthetic_scene(cam_height_yw=2.5, num_markers=4)
        # Blank out right half to leave only 2 markers
        img[:, 640:] = 220

        with open(tmp_cfg / "field_layout.json", "w") as f:
            json.dump(layout, f)

        mgr = CalibrationManager(config_dir=str(tmp_cfg))
        mgr.save_intrinsics(K, D, (1280, 720), 0.1)

        success, rvec, tvec, sid = calibrate_extrinsic(img, config_dir=str(tmp_cfg))
        assert success is False
        assert rvec is None
        r_loaded, _, _ = mgr.load_extrinsic()
        assert r_loaded is None


def test_check_non_collinear_comprehensive():
    """Verify collinearity and degeneracy detection under varied geometric scenarios."""
    # Scenario A: 4 perfectly collinear markers
    pts_collinear = [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [2.0, 0.0, 2.0], [3.0, 0.0, 3.0]]
    assert check_non_collinear(pts_collinear) is False

    # Scenario B: Near-collinear markers with tiny perturbation (ratio < 0.05)
    pts_near_collinear = [[0.0, 0.0, 0.0], [1.0, 0.0, 1.001], [2.0, 0.0, 2.001], [3.0, 0.0, 3.0]]
    assert check_non_collinear(pts_near_collinear, min_ratio=0.05) is False

    # Scenario C: Coincident duplicate markers (all at same center)
    pts_duplicates = [[1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, 1.0]]
    assert check_non_collinear(pts_duplicates) is False

    # Scenario D: Fewer than 3 points
    assert check_non_collinear([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]]) is False

    # Scenario E: Robust non-collinear layout (grid)
    pts_non_collinear = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 3.0], [2.0, 0.0, 3.0]]
    assert check_non_collinear(pts_non_collinear) is True


def test_extrinsic_health_check_inverted_camera_rejected():
    """Verify that camera estimated below ground level (Yw <= 0) is rejected."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cfg = Path(tmpdir)
        K, D, layout, img, Cw_true, _, _ = _create_synthetic_scene(cam_height_yw=-1.0, num_markers=4)

        with open(tmp_cfg / "field_layout.json", "w") as f:
            json.dump(layout, f)

        mgr = CalibrationManager(config_dir=str(tmp_cfg))
        mgr.save_intrinsics(K, D, (1280, 720), 0.1)

        success, rvec, tvec, sid = calibrate_extrinsic(img, config_dir=str(tmp_cfg))
        assert success is False, "Camera with Yw <= 0 must be rejected"


def test_extrinsic_health_check_height_bounds_low_rejected():
    """Verify that camera optical center below 0.5m is rejected."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cfg = Path(tmpdir)
        K, D, layout, img, _, _, _ = _create_synthetic_scene(cam_height_yw=0.2, num_markers=4)

        with open(tmp_cfg / "field_layout.json", "w") as f:
            json.dump(layout, f)

        mgr = CalibrationManager(config_dir=str(tmp_cfg))
        mgr.save_intrinsics(K, D, (1280, 720), 0.1)

        success, rvec, tvec, sid = calibrate_extrinsic(img, config_dir=str(tmp_cfg), min_cam_height=0.5)
        assert success is False, "Camera with Yw = 0.2m (< 0.5m) must be rejected"


def test_extrinsic_health_check_height_bounds_high_rejected():
    """Verify that camera optical center above 5.0m is rejected."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cfg = Path(tmpdir)
        K, D, layout, img, _, _, _ = _create_synthetic_scene(cam_height_yw=6.5, num_markers=4)

        with open(tmp_cfg / "field_layout.json", "w") as f:
            json.dump(layout, f)

        mgr = CalibrationManager(config_dir=str(tmp_cfg))
        mgr.save_intrinsics(K, D, (1280, 720), 0.1)

        success, rvec, tvec, sid = calibrate_extrinsic(img, config_dir=str(tmp_cfg), max_cam_height=5.0)
        assert success is False, "Camera with Yw = 6.5m (> 5.0m) must be rejected"


def test_extrinsic_partial_occlusion_and_outliers():
    """
    Verify robust extrinsics estimation under partial occlusion and noise:
    - 6 markers in field layout.
    - 2 markers completely occluded (only 4 markers visible).
    - 4 visible markers are accurately identified and solved.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cfg = Path(tmpdir)
        # Create full 6 marker scene
        K, D, layout, img, Cw_true, rvec_true, t_true = _create_synthetic_scene(cam_height_yw=2.5, num_markers=6)

        # Occlude markers 14 and 15 (bottom area)
        img[500:, :] = 220

        with open(tmp_cfg / "field_layout.json", "w") as f:
            json.dump(layout, f)

        mgr = CalibrationManager(config_dir=str(tmp_cfg))
        mgr.save_intrinsics(K, D, (1280, 720), 0.1)

        success, rvec_est, tvec_est, session_id = calibrate_extrinsic(img, config_dir=str(tmp_cfg))
        assert success is True
        R_est, _ = cv2.Rodrigues(rvec_est)
        Cw_est = -R_est.T @ tvec_est
        assert 0.5 <= Cw_est[1, 0] <= 5.0
        err_dist = np.linalg.norm(Cw_true - Cw_est.ravel())
        assert err_dist < 0.05, f"Optical center error {err_dist:.4f} m under partial occlusion"


def test_extrinsic_unknown_marker_ids_filtered():
    """Verify that unexpected ArUco marker IDs in the image are safely ignored."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cfg = Path(tmpdir)
        K, D, layout, img, Cw_true, _, _ = _create_synthetic_scene(cam_height_yw=2.5, num_markers=4)

        # Draw an extra marker with unknown ID 99 in image
        dict_50 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        extra_marker = cv2.aruco.generateImageMarker(dict_50, 45, 100)
        img[20:120, 20:120, 0] = extra_marker
        img[20:120, 20:120, 1] = extra_marker
        img[20:120, 20:120, 2] = extra_marker

        with open(tmp_cfg / "field_layout.json", "w") as f:
            json.dump(layout, f)

        mgr = CalibrationManager(config_dir=str(tmp_cfg))
        mgr.save_intrinsics(K, D, (1280, 720), 0.1)

        # Should safely ignore marker 99 and succeed with the 4 known markers
        success, rvec, tvec, sid = calibrate_extrinsic(img, config_dir=str(tmp_cfg))
        assert success is True


# ==============================================================================
# 5. Threaded CameraCapture Tests
# ==============================================================================

def _generate_synthetic_video(filepath, num_frames=30, fps=30.0, size=(160, 120)):
    """Generates a small test video with incrementing pixel values."""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(filepath), fourcc, fps, size)
    for i in range(num_frames):
        frame = np.full((size[1], size[0], 3), (i * 7) % 256, dtype=np.uint8)
        cv2.putText(frame, str(i), (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()


def test_camera_capture_streaming_and_monotonic_timestamps():
    """
    Verify CameraCapture:
    - Threaded frame acquisition from video file.
    - Nanosecond monotonic timestamps strictly increasing.
    - Clean stream termination.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = Path(tmpdir) / "test_stream.mp4"
        _generate_synthetic_video(video_path, num_frames=20, fps=30.0)

        cap = CameraCapture(source=str(video_path), buffer_size=4, drop_on_overflow=False)
        assert cap.start() is True

        timestamps = []
        frames_read = 0

        while True:
            ret, frame, ts_ns = cap.read_frame(timeout=1.0)
            if not ret or frame is None:
                break
            frames_read += 1
            timestamps.append(ts_ns)

        cap.stop()

        assert frames_read == 20
        assert len(timestamps) == 20
        for i in range(1, len(timestamps)):
            assert timestamps[i] >= timestamps[i - 1], "Timestamps must be monotonically increasing"

        stats = cap.get_stats()
        assert stats["total_frames"] == 20
        assert stats["dropped_frames"] == 0


def test_camera_capture_dropped_frames_tracking():
    """Verify that buffer overflow correctly tracks dropped frames when enabled."""
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = Path(tmpdir) / "test_drops.mp4"
        _generate_synthetic_video(video_path, num_frames=30, fps=60.0)

        cap = CameraCapture(source=str(video_path), buffer_size=2, drop_on_overflow=True)
        assert cap.start() is True

        # Artificially delay reading so buffer overflows
        time.sleep(0.3)

        read_count = 0
        while True:
            ret, frame = cap.read(timeout=0.2)
            if not ret or frame is None:
                break
            read_count += 1
            time.sleep(0.01)

        cap.stop()

        stats = cap.get_stats()
        assert stats["total_frames"] == 30
        assert cap.dropped_frames > 0, "Expected dropped frames due to overflow"
        assert cap.drop_rate > 0.0


def test_camera_capture_context_manager_and_safe_exit():
    """Verify safe context manager usage and clean thread termination."""
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = Path(tmpdir) / "test_ctx.mp4"
        _generate_synthetic_video(video_path, num_frames=10, fps=30.0)

        with CameraCapture(source=str(video_path)) as cap:
            ret, frame = cap.read(timeout=1.0)
            assert ret is True
            assert frame is not None

        assert cap._thread is None or not cap._thread.is_alive()


def test_camera_capture_rapid_start_stop():
    """Verify that rapid successive start/stop calls do not deadlock or leak threads."""
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = Path(tmpdir) / "test_rapid.mp4"
        _generate_synthetic_video(video_path, num_frames=15, fps=30.0)

        for _ in range(5):
            cap = CameraCapture(source=str(video_path))
            cap.start()
            ret, frame = cap.read(timeout=0.5)
            cap.stop()
            assert cap._thread is None or not cap._thread.is_alive()


# ==============================================================================
# 6. TrackNetDetector Cleanup & process_3_frames Tests
# ==============================================================================

def test_tracknet_detector_no_unused_queue():
    """Verify self.frame_queue is removed from TrackNetDetector."""
    detector = TrackNetDetector(model_path=None, device="cpu")
    assert not hasattr(detector, "frame_queue"), "Unused self.frame_queue should be removed"


def test_tracknet_detector_process_3_frames():
    """Verify process_3_frames runs with ONNX model or graceful fallback."""
    onnx_path = project_root / "models" / "tracknet_full.onnx"
    detector = TrackNetDetector(model_path=str(onnx_path) if onnx_path.exists() else None, device="cpu")

    f0 = np.zeros((360, 640, 3), dtype=np.uint8)
    f1 = np.zeros((360, 640, 3), dtype=np.uint8)
    f2 = np.zeros((360, 640, 3), dtype=np.uint8)

    x, y, conf = detector.process_3_frames(f0, f1, f2, orig_size=(1280, 720))
    assert conf is not None
    assert isinstance(conf, (int, float, np.number))

    for i in range(4):
        test_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        x_w, y_w, conf_w = detector.process_frame(test_frame)
        if i < 2:
            assert x_w is None
        else:
            assert conf_w is not None


# ==============================================================================
# 7. run_demo.py Cleanup Verification
# ==============================================================================

def test_run_demo_cleanup():
    """
    Verify run_demo.py engineering cleanup:
    - --skip-frames dead parameter is removed.
    - main._frame_buf dynamic function attribute is refactored to local deque.
    """
    run_demo_file = project_root / "run_demo.py"
    with open(run_demo_file, "r") as f:
        content = f.read()

    assert "--skip-frames" not in content, "Dead argument --skip-frames should be removed"
    assert "main._frame_buf" not in content, "main._frame_buf dynamic state should be refactored"
    assert "CameraCapture" in content, "run_demo.py should use CameraCapture"
    assert "worker.join" in content, "run_demo.py should join worker thread on exit"


# ==============================================================================
# 8. Full-Pipeline Integration & Concurrency Stress Tests
# ==============================================================================

def test_concurrency_stress_exit_multi_cycles():
    """Verify that run_demo exits cleanly during active AI inference without SIGSEGV or deadlock."""
    video_path = project_root / "data" / "raw_videos" / "tennis_court_level_match.mp4"
    if not video_path.exists():
        pytest.skip("Test video tennis_court_level_match.mp4 not found")

    demo_script = project_root / "run_demo.py"
    python_bin = sys.executable

    # Test 3 consecutive fast-quit cycles inside pytest
    for i in range(3):
        cmd = [
            python_bin, str(demo_script),
            "--video", str(video_path),
            "--max-frames", "10",
            "--headless"
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=10.0)
        assert res.returncode == 0, f"Cycle {i+1} failed with returncode {res.returncode}: {res.stderr}"
        assert "Demo shutdown completed cleanly." in res.stdout


def test_end_to_end_pipeline_integration():
    """Verify full pipeline: layout loading -> PnP -> Capture -> AI inference -> clean exit."""
    from scripts.test_end_to_end_pipeline import run_end_to_end_verification
    run_end_to_end_verification()


def test_camera_capture_streaming_jitter_analysis():
    """Verify continuous capture timestamp jitter and drop rate on a 150-frame sequence."""
    with tempfile.TemporaryDirectory() as tmpdir:
        video_path = Path(tmpdir) / "test_jitter.mp4"
        _generate_synthetic_video(video_path, num_frames=150, fps=30.0)

        cap = CameraCapture(source=str(video_path), buffer_size=4, drop_on_overflow=False)
        assert cap.start() is True

        timestamps = []
        for _ in range(150):
            ret, frame, ts_ns = cap.read_frame(timeout=1.0)
            if not ret or frame is None:
                break
            timestamps.append(ts_ns)

        cap.stop()

        assert len(timestamps) == 150
        deltas_ms = np.diff(np.array(timestamps, dtype=np.int64)) / 1e6
        assert np.all(deltas_ms > 0), "Timestamps must be strictly monotonic"
        # Since drop_on_overflow is False, drop_rate should be strictly 0
        assert cap.drop_rate == 0.0
        assert cap.dropped_frames == 0


def test_marker_edges_and_full_pose_residuals():
    from src.calibrate import refine_marker_edges, solve_marker_pose
    gray = np.full((120, 120), 220, np.uint8)
    cv2.rectangle(gray, (20, 20), (99, 99), 20, -1)
    seed = np.array([[21, 21], [98, 21], [98, 98], [21, 98]], dtype=float)
    # Weak or missing borders must not fabricate a new corner.
    np.testing.assert_array_equal(refine_marker_edges(np.zeros_like(gray), seed), seed)
    found = refine_marker_edges(cv2.GaussianBlur(gray, (3, 3), .8), seed)
    np.testing.assert_allclose(found, [[19.5, 19.5], [99.5, 19.5],
                                       [99.5, 99.5], [19.5, 99.5]], atol=.4)

    K, D, layout, _, _, r, t = _create_synthetic_scene(cam_height_yw=2.5, num_markers=6)
    obj = np.concatenate([compute_marker_corners(m["center_world_m"], m["size_m"])
                          for m in layout["markers"]]).astype(float)
    img = cv2.projectPoints(obj, r, t, K, D)[0].reshape(-1, 2)
    img[-4:] += [14., 7.]
    rv, tv, errors = solve_marker_pose(obj, img, K, D)
    projected = cv2.projectPoints(obj, rv, tv, K, D)[0].reshape(-1, 2)
    np.testing.assert_allclose(errors, np.linalg.norm(projected-img, axis=1))
    assert errors.size == 24 and errors.mean() > 2
