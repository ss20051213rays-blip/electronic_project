"""
Stage 6 Unit & Integration Tests:
- Extension A: AdaptiveRoiManager (inverse affine mapping, adaptive sizing, 4-state FSM)
- Extension B: KinematicEkfTracker (numerical walkthrough, analytical Jacobian, Joseph PSD, adaptive gate, 15-frame coasting)
- Extension C: StreakMomentDecoder (dynamic tau_dyn, connected-component 2nd-moment subpixel centroid, collinearity gate)
- Extension D: CourtGeometryFilter (Ray-AABB Slab intersection + |d_i|<eps guard, ground forwardness, D_perp <= 0.20m, G2-b calibration gate)
- End-to-End 50-Trajectory Synthetic Ablation Study & Gate G2-a acceptance checks
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

CURRENT_FILE = Path(__file__).resolve()
REPO_ROOT = CURRENT_FILE.parent.parent
PROJECT_ROOT = REPO_ROOT / "EE318_Tennis_Trajectory"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

for p in (PROJECT_ROOT, SCRIPTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.adaptive_roi import AdaptiveRoiManager, RoiState
from src.camera_geometry import CameraModel
from src.court_geometry import CourtBounds, CourtGeometryFilter
from src.ekf_tracker import EkfState, KinematicEkfTracker
from src.streak_decoder import StreakMomentDecoder
from src.trajectory_simulator import ProjectileTruth, simulate_monocular_trajectory
from ablation_study import run_ablation_study


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_benchmark_camera_and_tracker() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, KinematicEkfTracker]:
    """Numerical walkthrough camera setup from Section 3.2.2 of the Stage 6 design doc."""
    K = np.array(
        [
            [1000.0, 0.0, 960.0],
            [0.0, 1000.0, 540.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist = np.zeros(5, dtype=np.float64)
    theta = math.radians(-15.0)
    R = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(theta), -math.sin(theta)],
            [0.0, math.sin(theta), math.cos(theta)],
        ],
        dtype=np.float64,
    )
    tvec = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    tracker = KinematicEkfTracker(K=K, dist=dist, R=R, tvec=tvec, sigma_a=1.5, sigma_pix=2.0)
    return K, dist, R, tvec, tracker


def _render_synthetic_streak(
    shape: tuple[int, int],
    center: tuple[float, float],
    angle_deg: float,
    length_px: float,
    sigma: float = 1.6,
    peak: float = 180.0,
) -> np.ndarray:
    """Render clean exposure-integrated linear streak segment on a 2D heatmap."""
    H, W = shape
    hm = np.zeros((H, W), dtype=np.float64)
    ang = math.radians(angle_deg)
    ux, uy = math.cos(ang), math.sin(ang)
    ts = np.linspace(-0.5 * length_px, 0.5 * length_px, 25)
    ys, xs = np.mgrid[0:H, 0:W]
    for d in ts:
        cx = center[0] + d * ux
        cy = center[1] + d * uy
        hm += peak * np.exp(-((xs - cx) ** 2 + (ys - cy) ** 2) / (2.0 * sigma ** 2))
    hm /= float(len(ts))
    # Rescale peak nicely back toward `peak`
    if hm.max() > 0:
        hm *= peak / hm.max()
    return hm


# ---------------------------------------------------------------------------
# Extension A: AdaptiveRoiManager Tests
# ---------------------------------------------------------------------------

def test_adaptive_roi_inverse_affine_and_magnification():
    mgr1080 = AdaptiveRoiManager(orig_shape=(1080, 1920), target_shape=(360, 640), base_roi_size=(216, 384))
    assert math.isclose(mgr1080.local_zoom_factor(), 640.0 / 384.0, rel_tol=1e-9)
    assert math.isclose(mgr1080.effective_magnification(), 5.0, rel_tol=1e-9)

    mgr720 = AdaptiveRoiManager(orig_shape=(720, 1280), target_shape=(360, 640), base_roi_size=(216, 384))
    assert math.isclose(mgr720.effective_magnification(), 1280.0 / 384.0, rel_tol=1e-9)

    frame_bgr = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame_gray = np.zeros((720, 1280), dtype=np.uint8)
    patch_bgr, bbox = mgr720.crop_patch(frame_bgr, center_pred=(640.3, 360.7))
    patch_gray, _ = mgr720.crop_patch(frame_gray, center_pred=(640.3, 360.7))
    assert patch_bgr.shape == (360, 640, 3)
    assert patch_gray.shape == (360, 640)
    assert bbox[2:] == (384, 216)

    # Check exact forward -> inverse affine round-trip
    local_pts = np.array([[0.0, 0.0], [320.5, 180.25], [640.0, 360.0]], dtype=np.float64)
    global_pts = mgr720.map_points_to_global(local_pts, bbox)
    for lp, gp in zip(local_pts, global_pts):
        gx, gy = mgr720.map_to_global((float(lp[0]), float(lp[1])), bbox)
        assert math.isclose(gx, float(gp[0]), abs_tol=1e-9)
        assert math.isclose(gy, float(gp[1]), abs_tol=1e-9)
        lx_rt = (gx - bbox[0]) * (640.0 / bbox[2])
        ly_rt = (gy - bbox[1]) * (360.0 / bbox[3])
        assert math.isclose(lx_rt, float(lp[0]), abs_tol=1e-9)
        assert math.isclose(ly_rt, float(lp[1]), abs_tol=1e-9)

    # Boundary clamping checks
    _, tl_bbox = mgr720.crop_patch(frame_bgr, center_pred=(-50.0, -20.0))
    assert tl_bbox[:2] == (0, 0)
    _, br_bbox = mgr720.crop_patch(frame_bgr, center_pred=(1500.0, 900.0))
    assert br_bbox == (1280 - 384, 720 - 216, 384, 216)


def test_adaptive_roi_box_aspect_and_expansion():
    mgr = AdaptiveRoiManager(orig_shape=(1080, 1920), target_shape=(360, 640), base_roi_size=(216, 384))
    w_min, h_min = mgr.compute_adaptive_box(sigma_u=1.0, sigma_v=1.0, v_px=10.0)
    assert (w_min, h_min) == (384, 216)

    w_big, h_big = mgr.compute_adaptive_box(sigma_u=150.0, sigma_v=90.0, v_px=600.0, dt=0.05)
    assert w_big > 384
    assert w_big * 9 == h_big * 16


def test_adaptive_roi_fsm_lifecycle_and_self_healing():
    mgr = AdaptiveRoiManager(orig_shape=(720, 1280), base_roi_size=(216, 384), n_init=3)
    assert mgr.state == RoiState.COLD_SEARCH

    # Warm-up speed jump resets back to COLD_SEARCH
    mgr.update_fsm(detected=True, obs_uv=(500.0, 300.0), dt=1.0 / 30.0, ekf_initialized=False)
    assert mgr.state == RoiState.WARM_UP
    mgr.update_fsm(detected=True, obs_uv=(900.0, 300.0), dt=1.0 / 30.0, ekf_initialized=False)  # 12000 px/s
    assert mgr.state == RoiState.COLD_SEARCH

    # Normal 3-frame warm-up -> FINE_ROI_TRACK
    mgr.update_fsm(detected=True, obs_uv=(500.0, 300.0), dt=1.0 / 30.0, ekf_initialized=False)
    mgr.update_fsm(detected=True, obs_uv=(510.0, 305.0), dt=1.0 / 30.0, ekf_initialized=False)
    mgr.update_fsm(detected=True, obs_uv=(520.0, 310.0), dt=1.0 / 30.0, pos_cov_trace=0.03, ekf_initialized=True)
    assert mgr.state == RoiState.FINE_ROI_TRACK

    # Trigger 1: 2 consecutive misses -> DEGRADED_COARSE -> recovery
    mgr.update_fsm(detected=False, pos_cov_trace=0.05, center_pred=(640.0, 360.0), roi_width=384, ekf_initialized=True)
    assert mgr.state == RoiState.FINE_ROI_TRACK
    mgr.update_fsm(detected=False, pos_cov_trace=0.05, center_pred=(640.0, 360.0), roi_width=384, ekf_initialized=True)
    assert mgr.state == RoiState.DEGRADED_COARSE
    mgr.update_fsm(detected=True, pos_cov_trace=0.04, mahalanobis_ok=True, ekf_initialized=True)
    assert mgr.state == RoiState.FINE_ROI_TRACK

    # Trigger 2: roi_width > 576 -> DEGRADED_COARSE
    mgr.update_fsm(detected=True, pos_cov_trace=0.04, center_pred=(640.0, 360.0), roi_width=592, ekf_initialized=True)
    assert mgr.state == RoiState.DEGRADED_COARSE

    # Prolonged coast > 15 frames -> COLD_SEARCH
    for _ in range(16):
        mgr.update_fsm(detected=False, pos_cov_trace=0.3, ekf_initialized=True)
    assert mgr.state == RoiState.COLD_SEARCH


# ---------------------------------------------------------------------------
# Extension B: KinematicEkfTracker Tests
# ---------------------------------------------------------------------------

def test_ekf_numerical_walkthrough_benchmark():
    """Exact verification against Section 3.2.2 item 6 numerical example."""
    _, _, _, _, ekf = _make_benchmark_camera_and_tracker()
    x0 = np.array([1.0, 1.5, 8.0, 5.0, 2.0, -15.0], dtype=np.float64)
    P0 = np.diag([0.01, 0.01, 0.01, 0.25, 0.25, 0.25])
    ekf.initialize(x0, P0)

    H, z_pred, Zc = ekf.compute_measurement_jacobian()
    assert math.isclose(Zc, 7.3392, abs_tol=1e-3)
    assert math.isclose(z_pred[0], 0.136255, abs_tol=1e-4)
    assert math.isclose(z_pred[1], 0.343287, abs_tol=1e-4)
    assert math.isclose(H[0, 0], 0.136255, abs_tol=1e-4)
    assert math.isclose(H[0, 1], 0.004805, abs_tol=1e-4)
    assert math.isclose(H[0, 2], -0.017933, abs_tol=1e-4)

    # Apply +3.0 px horizontal offset measurement and inspect delta_X_w ~ +0.0212 m
    u_obs = 1096.255 + 3.0
    v_obs = 883.287
    res = ekf.update_detailed(u_obs, v_obs, sigma_pix_curr=2.0)
    assert res.accepted
    delta_X = ekf.x[0] - x0[0]
    assert math.isclose(delta_X, 0.0212, abs_tol=1e-3)


def test_ekf_jacobian_matches_finite_differences_and_joseph_psd():
    K = np.array([[1100.0, 0.0, 640.0], [0.0, 1100.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.array([-0.15, 0.05, 0.001, -0.001, 0.0], dtype=np.float64)
    cam = CameraModel.from_look_at([0.5, 2.5, -14.0], [0.0, 1.0, 2.0], K, D, resolution=(1280, 720))
    ekf = KinematicEkfTracker.from_camera_model(cam, sigma_a=1.5, sigma_pix=2.0)

    truth = ProjectileTruth(
        p0_world=np.array([-1.0, 1.8, -2.0]),
        v0_world=np.array([2.2, 4.8, 9.5]),
        t0=0.0,
    )
    x_init = np.concatenate([truth.p0_world, truth.v0_world])
    ekf.initialize(x_init)

    H_ana, _, _ = ekf.compute_measurement_jacobian(x_init)
    eps = 1e-6
    H_fd = np.zeros_like(H_ana)
    for j in range(6):
        dx = np.zeros(6)
        dx[j] = eps
        _, zp, _ = ekf.compute_measurement_jacobian(x_init + dx)
        _, zm, _ = ekf.compute_measurement_jacobian(x_init - dx)
        H_fd[:, j] = (zp - zm) / (2.0 * eps)
    assert np.allclose(H_ana, H_fd, atol=1e-6)

    # Run noisy sequence + 8-frame occlusion + outlier rejection check
    sim = simulate_monocular_trajectory(truth, cam, fps=30.0, pixel_noise_std=1.5, rng_seed=7)
    ekf.initialize(x_init + np.array([0.05, 0.05, 0.1, -0.2, 0.2, -0.3]), np.diag([0.04]*3 + [0.5]*3))

    dt = 1.0 / 30.0
    for i in range(1, len(sim.timestamps_true)):
        ekf.predict(dt)
        if 10 <= i < 18:
            ok_coast, _ = ekf.coast()
            assert ok_coast
            assert ekf.state == EkfState.COASTING_DEGRADED
        else:
            ok_upd, _ = ekf.update(float(sim.pixels_noisy[i, 0]), float(sim.pixels_noisy[i, 1]))
            assert ok_upd
            assert ekf.state == EkfState.FINE_ROI_TRACK

        # Verify Joseph symmetry & strict positive definiteness every frame
        assert np.max(np.abs(ekf.P - ekf.P.T)) < 1e-12
        assert np.min(np.linalg.eigvalsh(ekf.P)) > 0.0

    # Adaptive gate check & outlier immutability
    assert math.isclose(ekf.compute_adaptive_gate(2.0), 5.991, rel_tol=1e-9)
    assert math.isclose(ekf.compute_adaptive_gate(4.0), 5.991 * 1.5, rel_tol=1e-9)

    x_before = ekf.x.copy()
    P_before = ekf.P.copy()
    rej, msg = ekf.update(10.0, 10.0)
    assert not rej and "Mahalanobis" in msg
    assert np.allclose(ekf.x, x_before)
    assert np.allclose(ekf.P, P_before)

    # Exceed max_coast_frames=15 triggers clean soft reset
    for _ in range(16):
        ekf.predict(dt)
        cont, _ = ekf.coast()
    assert not cont
    assert not ekf.initialized
    assert ekf.state == EkfState.COLD_SEARCH


# ---------------------------------------------------------------------------
# Extension C: StreakMomentDecoder Tests
# ---------------------------------------------------------------------------

def test_streak_decoder_dynamic_threshold_centroid_and_collinearity():
    dec = StreakMomentDecoder(base_thresh=100.0, min_thresh=45.0, v_ref=300.0, kappa_v=40.0)
    assert math.isclose(dec.compute_dynamic_threshold(0.0), 100.0, abs_tol=1e-9)
    assert math.isclose(dec.compute_dynamic_threshold(300.0), 60.0, abs_tol=1e-9)
    assert math.isclose(dec.compute_dynamic_threshold(900.0), 45.0, abs_tol=1e-9)

    # Low-peak (92 < 100) elongated 22px high-speed streak at 30 deg: clean & noisy comparison vs minMaxLoc
    rng = np.random.default_rng(123)
    true_center = (180.35, 110.65)
    hm_clean = _render_synthetic_streak((240, 320), true_center, angle_deg=30.0, length_px=22.0, sigma=2.2, peak=92.0)

    # Aligned velocity vector at 30 deg (mag 380 px/s -> tau_dyn ~ 49.3 < 92 < 100)
    vel_aligned = (380.0 * math.cos(math.radians(30.0)), 380.0 * math.sin(math.radians(30.0)))
    res_clean = dec.decode(hm_clean, velocity_px=vel_aligned)
    assert res_clean.accepted
    assert math.hypot(res_clean.center[0] - true_center[0], res_clean.center[1] - true_center[1]) < 0.15

    moment_errs = []
    peak_errs = []
    for s in range(15):
        hm_noisy = np.clip(hm_clean + rng.normal(0.0, 6.0, size=hm_clean.shape), 0.0, 255.0)
        res = dec.decode(hm_noisy, velocity_px=vel_aligned)
        assert res.accepted and res.center is not None
        assert res.threshold < 60.0
        assert res.elongation > 1.8
        moment_errs.append(math.hypot(res.center[0] - true_center[0], res.center[1] - true_center[1]))
        _, _, _, max_loc = cv2.minMaxLoc(hm_noisy)
        peak_errs.append(math.hypot(max_loc[0] - true_center[0], max_loc[1] - true_center[1]))
        if s == 0:
            ang_deg = math.degrees(res.theta)
            diff = abs(((ang_deg - 30.0 + 90.0) % 180.0) - 90.0)
            assert diff < 3.0

    assert float(np.std(moment_errs)) < 0.8
    assert max(moment_errs) < 0.85
    assert float(np.std(moment_errs)) < 0.4 * float(np.std(peak_errs))

    # Orthogonal velocity gate must reject this streak
    hm_noisy_one = np.clip(hm_clean + rng.normal(0.0, 6.0, size=hm_clean.shape), 0.0, 255.0)
    vel_ortho = (380.0 * math.cos(math.radians(120.0)), 380.0 * math.sin(math.radians(120.0)))
    res_rej = dec.decode(hm_noisy_one, velocity_px=vel_ortho)
    assert not res_rej.accepted

    # Multi-component isolation: orthogonal bright white-line distractor vs true aligned ball
    hm_multi = hm_clean.copy()
    hm_line = _render_synthetic_streak((240, 320), (60.0, 60.0), angle_deg=120.0, length_px=24.0, peak=210.0)
    hm_multi = np.maximum(hm_multi, hm_line)
    res_multi = dec.decode(hm_multi, velocity_px=vel_aligned)
    assert res_multi.accepted
    assert math.hypot(res_multi.center[0] - true_center[0], res_multi.center[1] - true_center[1]) < 0.15

    # Low-speed circular blob must NOT be falsely rejected by collinearity gate
    hm_circle = _render_synthetic_streak((120, 120), (60.25, 55.75), angle_deg=0.0, length_px=0.5, peak=160.0)
    res_circle = dec.decode(hm_circle, velocity_px=(0.0, 40.0))
    assert res_circle.accepted
    assert math.hypot(res_circle.center[0] - 60.25, res_circle.center[1] - 55.75) < 0.25


# ---------------------------------------------------------------------------
# Extension D: CourtGeometryFilter Tests
# ---------------------------------------------------------------------------

def test_court_geometry_filter_slab_aabb_ground_ray_dist_and_calib_gate():
    K = np.array([[1050.0, 0.0, 640.0], [0.0, 1050.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.zeros(5, dtype=np.float64)
    # Camera placed outside CourtBounds(-6..6, 0..8, -15..15) so out-of-court rays miss AABB
    cam = CameraModel.from_look_at([8.5, 4.0, -10.5], [0.0, 1.0, 2.5], K, D, resolution=(1280, 720))
    gf = CourtGeometryFilter.from_camera_model(cam, max_ray_dist_m=0.20)
    assert gf.is_active

    # Valid ball inside court
    ball_w = np.array([0.5, 1.2, 3.0], dtype=np.float64)
    uv_ball, _, _ = cam.project_points(ball_w.reshape(1, 3), return_visibility=True)
    res_ok = gf.validate_candidate(float(uv_ball[0, 0]), float(uv_ball[0, 1]), P_pred_3d=ball_w)
    assert res_ok.valid
    assert res_ok.d_perp is not None and res_ok.d_perp < 1e-6

    # Sky/rafter glint passing above Y_max = 8.0 before crossing X <= 6.0 -> Ray misses 3D court AABB
    sky_w = np.array([4.5, 10.5, -4.0], dtype=np.float64)
    uv_sky, _, _ = cam.project_points(sky_w.reshape(1, 3), return_visibility=True)
    res_sky = gf.validate_candidate(float(uv_sky[0, 0]), float(uv_sky[0, 1]))
    assert not res_sky.valid
    assert "AABB" in res_sky.reason

    # White-line distractor 0.6 m lateral offset -> inside AABB but rejected by D_perp > 0.20 m
    clutter_w = np.array([1.1, 1.2, 3.0], dtype=np.float64)
    uv_clutter, _, _ = cam.project_points(clutter_w.reshape(1, 3), return_visibility=True)
    res_clutter = gf.validate_candidate(float(uv_clutter[0, 0]), float(uv_clutter[0, 1]), P_pred_3d=ball_w)
    assert not res_clutter.valid
    assert "perpendicular distance" in res_clutter.reason

    # High lob above camera optical center (Y_w = 5.2 > C_w.y = 4.0) must NOT be falsely rejected by ground check
    lob_w = np.array([0.0, 5.2, 3.0], dtype=np.float64)
    uv_lob, _, _ = cam.project_points(lob_w.reshape(1, 3), return_visibility=True)
    res_lob = gf.validate_candidate(float(uv_lob[0, 0]), float(uv_lob[0, 1]), P_pred_3d=lob_w)
    assert res_lob.valid

    # Axis-parallel rays |d_i| < 1e-6 zero-division protection (inside & outside box)
    hit_x, _, _ = gf.intersect_aabb(np.array([1.0, 0.0, 0.0]), origin_world=np.array([0.0, 2.0, 0.0]))
    assert hit_x
    miss_y, _, _ = gf.intersect_aabb(np.array([0.0, 0.0, 1.0]), origin_world=np.array([0.0, 9.5, -14.5]))
    assert not miss_y

    # Calibration pre-condition gate (G2-b)
    gf_bad_intr = CourtGeometryFilter.from_camera_model(cam, intrinsic_rms_px=0.55)
    assert not gf_bad_intr.is_active
    assert gf_bad_intr.validate_candidate(float(uv_sky[0, 0]), float(uv_sky[0, 1])).degraded

    gf_bad_extr = CourtGeometryFilter.from_camera_model(cam, extrinsic_reproj_px=2.3)
    assert not gf_bad_extr.is_active

    gf_disabled = CourtGeometryFilter.from_camera_model(cam, calibration_valid=False)
    assert not gf_disabled.is_active


# ---------------------------------------------------------------------------
# End-to-End 50-Trajectory Synthetic Ablation Gate G2-a
# ---------------------------------------------------------------------------

def test_stage6_ablation_50_trajectories_gate_g2a():
    res = run_ablation_study(num_trajectories=50, seed=42, output_dir=None)
    assert res["num_trajectories"] == 50
    assert res["all_gates_passed"], f"Gate G2-a failed: {res['g2a_gates']} | summary={res['summary']}"
