"""
Stage 4 Automated Unit & Integration Test Suite:
- Camera projection consistency vs cv2.projectPoints & undistortion ray round-trip
- Multi-frame ray + timestamp + gravity-constrained 3D trajectory fitting
- Noise-free (< 1 mm), duration sweep, multi-viewpoint, pixel noise, dropout & jitter tests
- Covariance propagation & 95% confidence ellipse Monte Carlo calibration
- Geometric degeneracy & failure rejection (never fabricates fake landing points)
- Step 6 unknown-gravity diagnostic fitting & calibration-bias detection
- Stage 2 7-column CSV & CLI end-to-end integration
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

# Ensure EE318_Tennis_Trajectory is importable
CURRENT_FILE = Path(__file__).resolve()
if (CURRENT_FILE.parent.parent / "EE318_Tennis_Trajectory").is_dir():
    PROJECT_ROOT = CURRENT_FILE.parent.parent / "EE318_Tennis_Trajectory"
else:
    PROJECT_ROOT = CURRENT_FILE.parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration_manager import CalibrationManager
from src.camera_geometry import CameraModel, ObservationRay, ray_ground_intersection
from src.trajectory_fitter import CHI2_2DOF_95, FitStatus, GravityTrajectoryFitter
from src.trajectory_simulator import (
    ProjectileTruth,
    create_standard_court_cameras,
    simulate_monocular_trajectory,
)


def _default_truth() -> ProjectileTruth:
    return ProjectileTruth(
        p0_world=np.array([0.2, 1.35, 0.4], dtype=np.float64),
        v0_world=np.array([1.8, 3.8, 4.2], dtype=np.float64),
        t0=0.0,
        gravity=9.81,
        ground_y=0.0,
    )


# ==============================================================================
# 1. Camera Geometry, Projection Consistency & Viewing Ray Generation (Steps 1-2)
# ==============================================================================


@pytest.mark.parametrize(
    "dist_coeffs",
    [
        np.zeros(5, dtype=np.float64),
        np.array([-0.22, 0.08, 0.0015, -0.001, -0.015], dtype=np.float64),
        np.array([-0.15, 0.05, 0.001, -0.0005, -0.01, 0.04, -0.02, 0.005], dtype=np.float64),
    ],
)
def test_projection_consistency_manual_vs_cv2(dist_coeffs):
    """Verify manual pinhole + distortion projection matches cv2.projectPoints to machine precision."""
    K = np.array([[1120.0, 0.0, 960.0], [0.0, 1080.0, 540.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam = CameraModel.from_look_at(
        camera_pos_world=[4.5, 2.3, -1.5],
        target_world=[1.0, 0.8, 2.5],
        camera_matrix=K,
        dist_coeffs=dist_coeffs,
        resolution=(1920, 1080),
    )

    pts_w = np.array(
        [
            [0.0, 0.0, 2.0],
            [1.2, 1.5, 3.0],
            [2.0, 0.4, 4.5],
            [-0.5, 2.2, 1.8],
        ],
        dtype=np.float64,
    )
    uv_cv2 = cam.project_points(pts_w)
    uv_manual = cam.project_points_manual(pts_w)
    np.testing.assert_allclose(uv_manual, uv_cv2, atol=1e-9)


def test_pixel_to_ray_roundtrip_precision_with_distortion():
    """Verify pixel -> undistort -> world ray passes cleanly through original 3D points."""
    cam = create_standard_court_cameras(with_distortion=True)["corner_oblique"]
    pts_w = np.array(
        [
            [0.3, 1.2, 1.5],
            [1.8, 2.4, 3.2],
            [2.5, 0.1, 4.8],
        ],
        dtype=np.float64,
    )
    uv, in_front, in_bounds = cam.project_points(pts_w, return_visibility=True)
    assert np.all(in_front) and np.all(in_bounds)

    origins, dirs, norm_xy = cam.pixels_to_rays(uv)
    assert origins.shape == (3, 3)
    assert dirs.shape == (3, 3)
    assert norm_xy.shape == (3, 2)

    # Unit directions & exact optical center C_w = -R^T t
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=1e-12)
    expected_cw = (-cam.R.T @ cam.tvec).reshape(3)
    np.testing.assert_allclose(origins[0], expected_cw, atol=1e-12)

    # Point-to-ray perpendicular distance should be near machine epsilon
    rel = pts_w - origins
    proj_depths = np.einsum("ij,ij->i", rel, dirs)
    assert np.all(proj_depths > 0.5)
    perp_dist = np.linalg.norm(rel - proj_depths[:, None] * dirs, axis=1)
    assert np.max(perp_dist) < 1e-10


def test_camera_from_look_at_right_handed_and_upright():
    """Verify from_look_at produces proper SO(3) rotation with upright image orientation."""
    K = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam = CameraModel.from_look_at([4.0, 2.0, -2.0], [0.0, 0.5, 2.0], K, resolution=(1280, 720))

    np.testing.assert_allclose(cam.R.T @ cam.R, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(cam.R), 1.0, atol=1e-12)
    np.testing.assert_allclose(cam.camera_center_world, [4.0, 2.0, -2.0], atol=1e-12)

    # Higher Y_w must map to smaller image row v (top of image)
    uv_low = cam.project_points(np.array([0.0, 0.2, 2.0]))
    uv_high = cam.project_points(np.array([0.0, 1.8, 2.0]))
    assert uv_high[1] < uv_low[1]


def test_camera_from_calibration_manager_integration():
    """Verify CameraModel loads seamlessly from Stage 1 CalibrationManager."""
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = CalibrationManager(config_dir=tmpdir)
        cam_orig = create_standard_court_cameras(with_distortion=True)["side_elevated"]
        mgr.save_intrinsics(cam_orig.camera_matrix, cam_orig.dist_coeffs, cam_orig.resolution, 0.18)
        mgr.save_extrinsic("sess_stage4", cam_orig.rvec, cam_orig.tvec, 0.45, is_valid=True)

        cam_loaded = CameraModel.from_calibration_manager(mgr)
        np.testing.assert_allclose(cam_loaded.camera_matrix, cam_orig.camera_matrix, atol=1e-12)
        np.testing.assert_allclose(cam_loaded.dist_coeffs, cam_orig.dist_coeffs, atol=1e-12)
        np.testing.assert_allclose(
            cam_loaded.camera_center_world, cam_orig.camera_center_world, atol=1e-12
        )


def test_ray_ground_intersection():
    """Verify ray-ground plane intersection returns exact hit for downward ray and None for upward."""
    origin = np.array([1.0, 2.0, 0.0])
    down_dir = np.array([0.0, -1.0, 1.0]) / np.sqrt(2.0)
    hit = ray_ground_intersection(origin, down_dir, ground_y=0.0)
    assert hit is not None
    np.testing.assert_allclose(hit, [1.0, 0.0, 2.0], atol=1e-12)

    up_dir = np.array([0.0, 0.5, 1.0])
    assert ray_ground_intersection(origin, up_dir, ground_y=0.0) is None


# ==============================================================================
# 2. Noise-Free Accuracy & Multi-Viewpoint Acceptance (< 1 mm)
# ==============================================================================


@pytest.mark.parametrize(
    "viewpoint", ["side_elevated", "baseline_elevated", "corner_oblique", "high_angle"]
)
def test_noiseless_fit_landing_error_below_1mm_all_viewpoints(viewpoint):
    """Acceptance gate: noise-free synthetic landing error must be strictly < 1 mm across viewpoints."""
    cam = create_standard_court_cameras(with_distortion=True)[viewpoint]
    truth = _default_truth()
    true_land = truth.landing_point()
    true_t_land = truth.landing_time()
    assert true_land is not None and true_t_land is not None

    sim = simulate_monocular_trajectory(truth, cam, fps=30.0, pixel_noise_std=0.0)
    fitter = GravityTrajectoryFitter()
    res = fitter.fit_from_rays(sim.rays, camera_model=cam)

    assert res.success, f"Expected success for {viewpoint}, got {res.status}: {res.failure_reason}"
    assert res.status == FitStatus.SUCCESS
    assert res.landing_point is not None and res.landing_time is not None

    land_err_mm = float(np.linalg.norm(res.landing_point - true_land) * 1000.0)
    assert land_err_mm < 1.0, f"Viewpoint {viewpoint} landing error {land_err_mm:.6f} mm >= 1 mm"
    assert land_err_mm < 1e-4  # Actually sub-micron under double precision
    assert abs(res.landing_time - true_t_land) < 1e-7
    np.testing.assert_allclose(res.p0_world, truth.p0_world, atol=1e-7)
    np.testing.assert_allclose(res.v0_world, truth.v0_world, atol=1e-7)
    assert res.reproj_rmse_px is not None and res.reproj_rmse_px < 1e-8
    assert res.angular_rmse_rad is not None and res.angular_rmse_rad < 1e-10


def test_noiseless_fit_pure_ray_mode_without_camera_model():
    """Verify pure-ray angular LM mode (camera_model=None) also achieves < 1 mm landing error."""
    cam = create_standard_court_cameras(with_distortion=True)["side_elevated"]
    truth = _default_truth()
    true_land = truth.landing_point()
    assert true_land is not None

    sim = simulate_monocular_trajectory(truth, cam, fps=30.0, pixel_noise_std=0.0)
    fitter = GravityTrajectoryFitter()
    res = fitter.fit_from_rays(sim.rays, camera_model=None)

    assert res.success
    assert res.landing_point is not None
    land_err_mm = float(np.linalg.norm(res.landing_point - true_land) * 1000.0)
    assert land_err_mm < 1e-4
    assert res.angular_rmse_rad is not None and res.angular_rmse_rad < 1e-10


def test_noiseless_fit_large_epoch_timestamps_and_anisotropic_camera():
    """Verify numerical conditioning under Unix epoch timestamps (1.73e9 s) and fx != fy."""
    K = np.array([[1250.0, 0.0, 955.0], [0.0, 980.0, 545.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.array([-0.14, 0.05, 0.001, -0.001, -0.01, 0.03, -0.01, 0.002], dtype=np.float64)
    cam = CameraModel.from_look_at([4.8, 2.5, -1.0], [1.0, 0.8, 2.5], K, D, resolution=(1920, 1080))
    truth = ProjectileTruth(
        p0_world=np.array([0.0, 1.2, 0.5]),
        v0_world=np.array([1.5, 4.1, 3.6]),
        t0=1730000000.123456,
        gravity=9.81,
        ground_y=0.033,  # ball radius offset
    )
    true_land = truth.landing_point()
    assert true_land is not None

    sim = simulate_monocular_trajectory(truth, cam, fps=60.0, pixel_noise_std=0.0)
    fitter = GravityTrajectoryFitter(ground_y=0.033)
    res = fitter.fit_from_pixels(sim.valid_timestamps, sim.valid_pixels, cam, ground_y=0.033)

    assert res.success
    assert res.landing_point is not None
    assert float(np.linalg.norm(res.landing_point - true_land) * 1000.0) < 1e-3
    assert np.isclose(res.landing_point[1], 0.033, atol=1e-12)


def test_noiseless_and_noisy_radial_coplanar_motion_toward_camera():
    """Verify gravity breaks monocular depth ambiguity even for motion strictly in camera vertical plane."""
    K = np.array([[1100.0, 0.0, 960.0], [0.0, 1100.0, 540.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.array([-0.15, 0.05, 0.0, 0.0, 0.0], dtype=np.float64)
    cam = CameraModel.from_look_at([0.0, 2.5, -3.0], [0.0, 0.8, 2.0], K, D)
    truth = ProjectileTruth(
        p0_world=np.array([0.0, 1.3, 4.0]),
        v0_world=np.array([0.0, 3.5, -3.5]),
    )
    true_land = truth.landing_point()
    assert true_land is not None
    fitter = GravityTrajectoryFitter()

    sim_clean = simulate_monocular_trajectory(truth, cam, fps=30.0, pixel_noise_std=0.0)
    res_clean = fitter.fit_from_rays(sim_clean.rays, camera_model=cam)
    assert res_clean.success and res_clean.landing_point is not None
    assert float(np.linalg.norm(res_clean.landing_point - true_land) * 1000.0) < 1e-4

    sim_noisy = simulate_monocular_trajectory(truth, cam, fps=30.0, pixel_noise_std=1.0, rng_seed=42)
    res_noisy = fitter.fit_from_rays(sim_noisy.rays, camera_model=cam)
    assert res_noisy.success and res_noisy.landing_point is not None
    assert float(np.linalg.norm(res_noisy.landing_point[[0, 2]] - true_land[[0, 2]])) < 0.05


# ==============================================================================
# 3. Duration Sweep, Pixel Noise, Covariance Calibration, Dropout & Jitter (Step 5)
# ==============================================================================


def test_observation_duration_sweep_error_and_uncertainty_decrease():
    """Longer observation windows must yield smaller landing error and smaller predicted std."""
    cam = create_standard_court_cameras(with_distortion=True)["side_elevated"]
    truth = _default_truth()
    true_land = truth.landing_point()
    assert true_land is not None

    fitter = GravityTrajectoryFitter()
    durations = [0.30, 0.50, 0.70, 0.90]
    median_errs = []
    mean_stds = []

    for dur in durations:
        errs = []
        stds = []
        for seed in range(25):
            sim = simulate_monocular_trajectory(
                truth, cam, fps=30.0, duration_s=dur, pixel_noise_std=1.0, rng_seed=100 + seed
            )
            res = fitter.fit_from_rays(sim.rays, camera_model=cam)
            assert res.success and res.landing_point is not None and res.landing_std_m is not None
            errs.append(float(np.linalg.norm(res.landing_point[[0, 2]] - true_land[[0, 2]])))
            stds.append(res.landing_std_m)
        median_errs.append(float(np.median(errs)))
        mean_stds.append(float(np.mean(stds)))

    # Strict monotonic improvement across increasing observation horizons
    for i in range(len(durations) - 1):
        assert median_errs[i + 1] < median_errs[i], f"Duration errors not decreasing: {median_errs}"
        assert mean_stds[i + 1] < mean_stds[i], f"Duration stds not decreasing: {mean_stds}"
    # Full-arc 0.90s prediction at 1 px noise should be very accurate (< 3 cm median)
    assert median_errs[-1] < 0.03


def test_pixel_noise_monotonic_error_trend():
    """Acceptance gate: landing error trend under pixel noise must be explainable and grow overall."""
    cam = create_standard_court_cameras(with_distortion=True)["side_elevated"]
    truth = _default_truth()
    true_land = truth.landing_point()
    assert true_land is not None

    fitter = GravityTrajectoryFitter()
    noise_levels = [0.0, 0.5, 1.0, 2.0, 4.0]
    mean_errs = []

    for sigma in noise_levels:
        errs = []
        for seed in range(25):
            sim = simulate_monocular_trajectory(
                truth, cam, fps=30.0, pixel_noise_std=sigma, rng_seed=500 + seed
            )
            res = fitter.fit_from_rays(sim.rays, camera_model=cam)
            assert res.success and res.landing_point is not None
            errs.append(float(np.linalg.norm(res.landing_point[[0, 2]] - true_land[[0, 2]])))
        mean_errs.append(float(np.mean(errs)))

    assert mean_errs[0] < 1e-6
    for i in range(len(noise_levels) - 1):
        assert mean_errs[i + 1] > mean_errs[i], f"Noise errors did not grow monotonically: {mean_errs}"
    # Check approximate linear scaling: error at 4 px should be ~2x error at 2 px
    ratio_4_to_2 = mean_errs[4] / mean_errs[3]
    assert 1.7 < ratio_4_to_2 < 2.3


def test_covariance_and_95_ellipse_monte_carlo_calibration():
    """Verify propagated 2x2 landing covariance & 95% confidence ellipse match empirical scatter."""
    cam = create_standard_court_cameras(with_distortion=True)["corner_oblique"]
    truth = _default_truth()
    true_land = truth.landing_point()
    assert true_land is not None

    fitter = GravityTrajectoryFitter()
    n_trials = 80
    inside_95 = 0
    emp_sq_errs = []
    pred_vars = []

    for seed in range(n_trials):
        sim = simulate_monocular_trajectory(
            truth, cam, fps=30.0, duration_s=0.65, pixel_noise_std=1.5, rng_seed=900 + seed
        )
        res = fitter.fit_from_rays(sim.rays, camera_model=cam)
        assert res.success and res.landing_point is not None and res.landing_cov is not None
        assert res.confidence_ellipse_95 is not None
        assert res.confidence_ellipse_95["semi_major_m"] >= res.confidence_ellipse_95["semi_minor_m"] >= 0.0

        diff_xz = res.landing_point[[0, 2]] - true_land[[0, 2]]
        mahal2 = float(diff_xz @ np.linalg.inv(res.landing_cov) @ diff_xz)
        if mahal2 <= CHI2_2DOF_95:
            inside_95 += 1
        emp_sq_errs.append(float(np.dot(diff_xz, diff_xz)))
        pred_vars.append(float(np.trace(res.landing_cov)))

    coverage = inside_95 / n_trials
    # Empirical coverage for 80 trials around nominal 95% should comfortably lie in [0.80, 1.00]
    assert 0.80 <= coverage <= 1.0, f"95% ellipse empirical coverage {coverage:.2%} out of expected range"
    # Empirical RMS error vs predicted RMS std should agree within 35%
    emp_rms = float(np.sqrt(np.mean(emp_sq_errs)))
    pred_rms = float(np.sqrt(np.mean(pred_vars)))
    assert 0.65 * pred_rms <= emp_rms <= 1.35 * pred_rms


def test_dropout_and_consecutive_occlusion_robustness():
    """Verify accurate landing estimation under 30% random dropout and 8-frame consecutive occlusion."""
    cam = create_standard_court_cameras(with_distortion=True)["side_elevated"]
    truth = _default_truth()
    true_land = truth.landing_point()
    assert true_land is not None

    fitter = GravityTrajectoryFitter()

    # Case A: 30% random dropout + 1.0 px noise
    sim_rand = simulate_monocular_trajectory(
        truth, cam, fps=30.0, pixel_noise_std=1.0, dropout_rate=0.30, rng_seed=77
    )
    res_rand = fitter.fit_from_rays(sim_rand.rays, camera_model=cam)
    assert res_rand.success and res_rand.landing_point is not None
    assert float(np.linalg.norm(res_rand.landing_point[[0, 2]] - true_land[[0, 2]])) < 0.05

    # Case B: 8-frame consecutive mid-flight occlusion (frames 10..17 missed)
    sim_burst = simulate_monocular_trajectory(
        truth,
        cam,
        fps=30.0,
        pixel_noise_std=1.0,
        dropout_indices=list(range(10, 18)),
        rng_seed=88,
    )
    res_burst = fitter.fit_from_rays(sim_burst.rays, camera_model=cam)
    assert res_burst.success and res_burst.landing_point is not None
    assert float(np.linalg.norm(res_burst.landing_point[[0, 2]] - true_land[[0, 2]])) < 0.05


def test_timestamp_jitter_monotonic_degradation():
    """Verify graceful, monotonic landing error increase under per-frame timestamp jitter."""
    cam = create_standard_court_cameras(with_distortion=True)["side_elevated"]
    truth = _default_truth()
    true_land = truth.landing_point()
    assert true_land is not None

    fitter = GravityTrajectoryFitter()
    jitters_ms = [0.0, 0.5, 1.5, 4.0]
    median_errs = []

    for j_ms in jitters_ms:
        errs = []
        for seed in range(20):
            sim = simulate_monocular_trajectory(
                truth,
                cam,
                fps=30.0,
                pixel_noise_std=0.0,
                timestamp_jitter_std=j_ms / 1000.0,
                rng_seed=1200 + seed,
            )
            res = fitter.fit_from_rays(sim.rays, camera_model=cam)
            assert res.success and res.landing_point is not None
            errs.append(float(np.linalg.norm(res.landing_point[[0, 2]] - true_land[[0, 2]])))
        median_errs.append(float(np.median(errs)))

    assert median_errs[0] < 1e-6
    for i in range(len(jitters_ms) - 1):
        assert median_errs[i + 1] > median_errs[i]
    # Even at 4 ms jitter, median error remains bounded (< 10 cm)
    assert median_errs[-1] < 0.10


# ==============================================================================
# 4. Geometric Degeneracy & Failure Rejection (Step 4: Never Fabricate Landing)
# ==============================================================================


def test_reject_insufficient_observations():
    cam = create_standard_court_cameras()["side_elevated"]
    truth = _default_truth()
    sim = simulate_monocular_trajectory(truth, cam, fps=30.0)
    fitter = GravityTrajectoryFitter(min_observations=4)

    for k in [0, 2, 3]:
        res = fitter.fit_from_rays(sim.rays[:k], camera_model=cam)
        assert not res.success
        assert res.status == FitStatus.INSUFFICIENT_OBSERVATIONS
        assert res.landing_point is None
        assert res.landing_time is None


def test_reject_insufficient_time_span():
    cam = create_standard_court_cameras()["side_elevated"]
    truth = _default_truth()
    sim = simulate_monocular_trajectory(truth, cam, fps=1000.0, duration_s=0.01)
    fitter = GravityTrajectoryFitter(min_time_span_s=0.05)

    res = fitter.fit_from_rays(sim.rays, camera_model=cam)
    assert not res.success
    assert res.status == FitStatus.INSUFFICIENT_TIME_SPAN
    assert res.landing_point is None


def test_reject_degenerate_stationary_rays():
    """Identical rays across all timestamps have zero parallax and must fail cleanly."""
    cam = create_standard_court_cameras()["side_elevated"]
    ray0 = cam.pixel_to_ray(960.0, 540.0, t=0.0)
    rays = [
        ObservationRay(
            t=i * 0.033,
            origin_world=ray0.origin_world,
            direction_world=ray0.direction_world,
            u=ray0.u,
            v=ray0.v,
        )
        for i in range(15)
    ]
    fitter = GravityTrajectoryFitter()
    res = fitter.fit_from_rays(rays, camera_model=cam)
    assert not res.success
    assert res.status == FitStatus.DEGENERATE_GEOMETRY
    assert res.landing_point is None


def test_reject_degenerate_overhead_gravity_collinear():
    """Camera looking straight down along gravity at a purely vertical drop has unobservable depth."""
    K = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cam = CameraModel.from_look_at(
        camera_pos_world=[0.0, 6.0, 0.0],
        target_world=[0.0, 0.0, 0.0],
        camera_matrix=K,
        resolution=(1280, 720),
    )
    # Ball drops strictly along the optical axis (x=0, z=0) -> constant pixel (640, 360)
    truth = ProjectileTruth(
        p0_world=np.array([0.0, 4.0, 0.0]),
        v0_world=np.array([0.0, 0.0, 0.0]),
    )
    sim = simulate_monocular_trajectory(truth, cam, fps=30.0)
    fitter = GravityTrajectoryFitter()
    res = fitter.fit_from_rays(sim.rays, camera_model=cam)
    assert not res.success
    assert res.status in (FitStatus.DEGENERATE_GEOMETRY, FitStatus.INVALID_DEPTH)
    assert res.landing_point is None


def test_reject_nan_and_corrupted_observations():
    cam = create_standard_court_cameras()["side_elevated"]
    fitter = GravityTrajectoryFitter()

    # NaN pixel input
    ts = np.linspace(0.0, 0.5, 10)
    uv_nan = np.full((10, 2), 500.0)
    uv_nan[3, 0] = np.nan
    res_nan = fitter.fit_from_pixels(ts, uv_nan, cam)
    assert not res_nan.success
    assert res_nan.status == FitStatus.NUMERICAL_INSTABILITY
    assert res_nan.landing_point is None

    # Wildly corrupted non-ballistic random pixels
    rng = np.random.default_rng(123)
    uv_rand = rng.uniform(low=[100, 100], high=[1800, 950], size=(20, 2))
    res_bad = fitter.fit_from_pixels(np.linspace(0.0, 0.6, 20), uv_rand, cam)
    assert not res_bad.success
    assert res_bad.status in (
        FitStatus.EXCESSIVE_RESIDUAL,
        FitStatus.INVALID_DEPTH,
        FitStatus.NO_GROUND_INTERSECTION,
        FitStatus.DEGENERATE_GEOMETRY,
    )
    assert res_bad.landing_point is None


def test_reject_no_ground_intersection():
    """Ball already below ground_y moving downward must return NO_GROUND_INTERSECTION."""
    cam = create_standard_court_cameras()["side_elevated"]
    # Simulate a ball flying above ground_y = 0, then ask fitter for ground_y = 5.0 (unreachable)
    truth = _default_truth()
    sim = simulate_monocular_trajectory(truth, cam, fps=30.0, pixel_noise_std=0.0)
    fitter = GravityTrajectoryFitter(ground_y=5.0)
    res = fitter.fit_from_rays(sim.rays, camera_model=cam, ground_y=5.0)
    assert not res.success
    assert res.status == FitStatus.NO_GROUND_INTERSECTION
    assert res.landing_point is None
    assert res.landing_time is None


# ==============================================================================
# 5. Step 6: Unknown-Gravity Diagnostic Fitting & Calibration Bias Detection
# ==============================================================================


def test_gravity_diagnostic_height_anchor_nominal():
    """With ground-impact timestamp anchor (Y_w=0), unknown g is recovered to machine precision."""
    cam = create_standard_court_cameras(with_distortion=True)["side_elevated"]
    truth = _default_truth()
    true_t_land = truth.landing_time()
    assert true_t_land is not None

    sim = simulate_monocular_trajectory(truth, cam, fps=30.0, pixel_noise_std=0.0)
    fitter = GravityTrajectoryFitter()
    diag = fitter.fit_gravity_diagnostic(
        sim.rays,
        camera_model=cam,
        anchor_time=true_t_land,
        anchor_y=0.0,
        gravity_ref=9.81,
        tolerance_pct=5.0,
    )
    assert diag.success
    assert diag.anchor_mode == "anchor_height"
    assert diag.within_tolerance
    assert diag.gravity_est is not None
    assert abs(diag.gravity_est - 9.81) < 1e-6
    assert diag.relative_error_pct is not None and diag.relative_error_pct < 1e-4


def test_gravity_diagnostic_known_landing_xz_nominal():
    """With measured powder mark (X_gt, Z_gt) and NO impact timestamp, unknown g is recovered."""
    cam = create_standard_court_cameras(with_distortion=True)["corner_oblique"]
    truth = _default_truth()
    true_land = truth.landing_point()
    assert true_land is not None

    sim = simulate_monocular_trajectory(truth, cam, fps=30.0, pixel_noise_std=0.0)
    fitter = GravityTrajectoryFitter()
    diag = fitter.fit_gravity_diagnostic(
        sim.rays,
        camera_model=cam,
        known_landing_xz=(float(true_land[0]), float(true_land[2])),
        gravity_ref=9.81,
        tolerance_pct=5.0,
    )
    assert diag.success
    assert diag.anchor_mode == "known_landing_xz"
    assert diag.within_tolerance
    assert diag.gravity_est is not None
    assert abs(diag.gravity_est - 9.81) < 1e-4


def test_gravity_diagnostic_multicamera_no_anchor():
    """Multi-camera rays break scale ambiguity directly without needing a height anchor."""
    cams = create_standard_court_cameras(with_distortion=True)
    truth = _default_truth()
    sim_a = simulate_monocular_trajectory(truth, cams["side_elevated"], fps=30.0)
    sim_b = simulate_monocular_trajectory(truth, cams["corner_oblique"], fps=30.0)
    combined_rays = sim_a.rays + sim_b.rays

    fitter = GravityTrajectoryFitter()
    diag = fitter.fit_gravity_diagnostic(combined_rays, gravity_ref=9.81, tolerance_pct=5.0)
    assert diag.success
    assert diag.anchor_mode == "multi_camera"
    assert diag.within_tolerance
    assert diag.gravity_est is not None
    assert abs(diag.gravity_est - 9.81) < 1e-5


def test_gravity_diagnostic_static_unanchored_returns_scale_ambiguous():
    """Static monocular camera without anchor has exact scale invariance and must return SCALE_AMBIGUOUS."""
    cam = create_standard_court_cameras()["side_elevated"]
    truth = _default_truth()
    sim = simulate_monocular_trajectory(truth, cam, fps=30.0)

    fitter = GravityTrajectoryFitter()
    diag = fitter.fit_gravity_diagnostic(sim.rays, camera_model=cam)
    assert not diag.success
    assert diag.status == FitStatus.SCALE_AMBIGUOUS
    assert diag.gravity_est is None


def test_gravity_diagnostic_detects_time_and_scale_errors():
    """Step 6 diagnostic must flag >5% gravity deviation when time base or world scale is wrong."""
    cam = create_standard_court_cameras(with_distortion=True)["side_elevated"]
    truth = _default_truth()
    true_t_land = truth.landing_time()
    assert true_t_land is not None
    sim = simulate_monocular_trajectory(truth, cam, fps=30.0, pixel_noise_std=0.0)
    fitter = GravityTrajectoryFitter()

    # Error 1: Timestamp clock runs 10% too fast (t_wrong = 0.90 * t_true) -> g_est = 9.81 / 0.81 = 12.11
    diag_time = fitter.fit_gravity_diagnostic_from_pixels(
        timestamps=sim.valid_timestamps * 0.90,
        pixels_uv=sim.valid_pixels,
        camera_model=cam,
        anchor_time=true_t_land * 0.90,
        anchor_y=0.0,
        gravity_ref=9.81,
        tolerance_pct=5.0,
    )
    assert diag_time.success
    assert not diag_time.within_tolerance
    assert diag_time.gravity_est is not None
    assert abs(diag_time.gravity_est - (9.81 / 0.81)) < 1e-4
    assert diag_time.relative_error_pct is not None and diag_time.relative_error_pct > 20.0
    assert len(diag_time.diagnostic_hints) >= 2

    # Error 2: World/ArUco scale 10% too large (camera translation tvec scaled by 1.10) -> g_est = 1.10 * 9.81
    cam_scaled = CameraModel(
        camera_matrix=cam.camera_matrix,
        dist_coeffs=cam.dist_coeffs,
        rvec=cam.rvec,
        tvec=cam.tvec * 1.10,
        resolution=cam.resolution,
    )
    diag_scale = fitter.fit_gravity_diagnostic_from_pixels(
        timestamps=sim.valid_timestamps,
        pixels_uv=sim.valid_pixels,
        camera_model=cam_scaled,
        anchor_time=true_t_land,
        anchor_y=0.0,
        gravity_ref=9.81,
        tolerance_pct=5.0,
    )
    assert diag_scale.success
    assert not diag_scale.within_tolerance
    assert diag_scale.gravity_est is not None
    assert abs(diag_scale.gravity_est - (9.81 * 1.10)) < 1e-4
    assert diag_scale.relative_error_pct is not None and abs(diag_scale.relative_error_pct - 10.0) < 0.1


# ==============================================================================
# 6. Stage 2 Standard 7-Column CSV & CLI Integration
# ==============================================================================


def test_stage2_csv_end_to_end_fit():
    """Export synthetic trajectory to Stage 2 7-column CSV (with warmup & missed) and fit via fit_from_csv."""
    cam = create_standard_court_cameras(with_distortion=True)["baseline_elevated"]
    truth = _default_truth()
    true_land = truth.landing_point()
    assert true_land is not None

    sim = simulate_monocular_trajectory(
        truth,
        cam,
        fps=30.0,
        pixel_noise_std=0.0,
        warmup_frames=2,
        dropout_indices=[7, 14, 21],
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = sim.save_detections_csv(Path(tmpdir) / "stage2_detections.csv")
        fitter = GravityTrajectoryFitter()
        res = fitter.fit_from_csv(csv_path, cam, min_conf=100.0)

        assert res.success
        assert res.landing_point is not None
        assert res.num_observations == len(sim.frame_indices)
        assert res.num_valid_observations == int(np.sum(sim.valid_mask))
        assert float(np.linalg.norm(res.landing_point - true_land) * 1000.0) < 1e-3


def test_cli_benchmark_and_fit_modes():
    """Verify scripts/fit_trajectory_offline.py runs cleanly in both benchmark and fit modes."""
    script_path = PROJECT_ROOT / "scripts" / "fit_trajectory_offline.py"
    assert script_path.exists()

    # 1. Benchmark mode
    proc_bench = subprocess.run(
        [sys.executable, str(script_path), "--mode", "benchmark", "--trials", "5"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bench.returncode == 0, f"Benchmark CLI failed: {proc_bench.stderr}"
    bench_data = json.loads(proc_bench.stdout)
    for vp_name, vp_info in bench_data["noise_free_viewpoints"].items():
        assert vp_info["success"] is True
        assert vp_info["landing_error_mm"] < 1.0, f"{vp_name} error >= 1 mm"

    # 2. CSV fit + gravity diagnostic mode
    cam = create_standard_court_cameras(with_distortion=True)["side_elevated"]
    truth = _default_truth()
    true_t_land = truth.landing_time()
    assert true_t_land is not None
    sim = simulate_monocular_trajectory(truth, cam, fps=30.0, pixel_noise_std=0.0, warmup_frames=2)

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_dir = Path(tmpdir) / "config"
        mgr = CalibrationManager(config_dir=str(cfg_dir))
        mgr.save_intrinsics(cam.camera_matrix, cam.dist_coeffs, cam.resolution, 0.15)
        mgr.save_extrinsic("sess_cli", cam.rvec, cam.tvec, 0.30, is_valid=True)
        csv_path = sim.save_detections_csv(Path(tmpdir) / "det.csv")

        proc_fit = subprocess.run(
            [
                sys.executable,
                str(script_path),
                "--mode",
                "fit",
                "--csv",
                str(csv_path),
                "--config-dir",
                str(cfg_dir),
                "--diagnose-gravity",
                "--anchor-time",
                f"{true_t_land:.8f}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_fit.returncode == 0, f"Fit CLI failed: {proc_fit.stderr}"
        fit_data = json.loads(proc_fit.stdout)
        assert fit_data["trajectory_fit"]["success"] is True
        assert fit_data["gravity_diagnostic"]["within_tolerance"] is True
        assert abs(fit_data["gravity_diagnostic"]["gravity_est"] - 9.81) < 1e-4
