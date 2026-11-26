"""
Extension B: 6D gravity-constrained Extended Kalman Filter (EKF) tracker.

Implements:
- 6D ballistic state vector x = [X, Y, Z, Vx, Vy, Vz]^T (Y_w up, g = [0, -9.81, 0]).
- Continuous white-noise acceleration process covariance Q_k.
- Dimensionless normalized camera-plane measurement z_k = [x_n, y_n]^T obtained
  via high-precision lens undistortion, guaranteeing dimensional homogeneity
  for analytical Jacobian H_k, innovation covariance S_k, and Kalman gain K_k.
- Noise-adaptive Mahalanobis gating + Joseph-form covariance update.
- Up to 15-frame inertial coasting during net/racket occlusion and safe soft reset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from src.camera_geometry import CameraModel, _undistort_points_high_precision
    from src.trajectory_fitter import GravityTrajectoryFitter, STANDARD_GRAVITY
except ImportError:
    from camera_geometry import CameraModel, _undistort_points_high_precision
    from trajectory_fitter import GravityTrajectoryFitter, STANDARD_GRAVITY


CHI2_2DOF_95 = 5.991


class EkfState(str, Enum):
    """Ballistic EKF lifecycle states."""

    COLD_SEARCH = "COLD_SEARCH"
    WARM_UP = "WARM_UP"
    FINE_ROI_TRACK = "FINE_ROI_TRACK"
    COASTING_DEGRADED = "COASTING_DEGRADED"


@dataclass
class EkfUpdateResult:
    """Structured output of an EKF measurement update attempt."""

    accepted: bool
    reason: str
    d_m_sq: Optional[float]
    gamma_gate: float
    innovation: Optional[np.ndarray]
    S: Optional[np.ndarray]
    K_gain: Optional[np.ndarray]
    state: EkfState


class KinematicEkfTracker:
    """
    6D ballistic gravity-constrained EKF for monocular tennis tracking.
    """

    def __init__(
        self,
        K: np.ndarray,
        dist: Optional[np.ndarray],
        R: np.ndarray,
        tvec: np.ndarray,
        sigma_a: float = 1.5,
        sigma_pix: float = 2.0,
        gravity: float = STANDARD_GRAVITY,
        max_coast_frames: int = 15,
        pos_trace_reset_threshold: float = 1.0,
        chi2_base_gate: float = CHI2_2DOF_95,
        adapt_gain: float = 0.25,
        min_depth_m: float = 0.1,
    ) -> None:
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.dist = (
            np.zeros(5, dtype=np.float64)
            if dist is None
            else np.asarray(dist, dtype=np.float64).reshape(-1)
        )
        self.R = np.asarray(R, dtype=np.float64).reshape(3, 3)
        self.tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        rvec, _ = cv2.Rodrigues(self.R)
        self.rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)

        self.fx = float(self.K[0, 0])
        self.fy = float(self.K[1, 1])
        self.cx = float(self.K[0, 2])
        self.cy = float(self.K[1, 2])

        self.sigma_a = float(sigma_a)
        self.sigma_pix = float(sigma_pix)
        self.gravity = float(gravity)
        self.g = np.array([0.0, -self.gravity, 0.0], dtype=np.float64)
        self.max_coast_frames = int(max_coast_frames)
        self.pos_trace_reset_threshold = float(pos_trace_reset_threshold)
        self.chi2_base_gate = float(chi2_base_gate)
        self.adapt_gain = float(adapt_gain)
        self.min_depth_m = float(min_depth_m)

        self.state: EkfState = EkfState.COLD_SEARCH
        self.x: np.ndarray = np.zeros(6, dtype=np.float64)
        self.P: np.ndarray = np.eye(6, dtype=np.float64)
        self.coast_count: int = 0
        self.initialized: bool = False

    @classmethod
    def from_camera_model(
        cls,
        camera_model: CameraModel,
        **kwargs,
    ) -> "KinematicEkfTracker":
        """Construct tracker directly from a calibrated CameraModel."""
        return cls(
            K=camera_model.camera_matrix,
            dist=camera_model.dist_coeffs,
            R=camera_model.R,
            tvec=camera_model.tvec,
            **kwargs,
        )

    def initialize(
        self,
        x0: np.ndarray,
        P0: Optional[np.ndarray] = None,
        state: EkfState = EkfState.FINE_ROI_TRACK,
    ) -> None:
        """Initialize 6D state vector and symmetric PSD covariance matrix."""
        self.x = np.asarray(x0, dtype=np.float64).reshape(6).copy()
        if P0 is None:
            self.P = np.diag([0.01, 0.01, 0.01, 0.25, 0.25, 0.25]).astype(np.float64)
        else:
            P_arr = np.asarray(P0, dtype=np.float64).reshape(6, 6).copy()
            self.P = 0.5 * (P_arr + P_arr.T)
        self.coast_count = 0
        self.initialized = True
        self.state = state

    def initialize_from_observations(
        self,
        timestamps: Sequence[float] | np.ndarray,
        pixels_uv: np.ndarray,
        camera_model: Optional[CameraModel] = None,
        gravity: Optional[float] = None,
        resolution: Tuple[int, int] = (1280, 720),
    ) -> Tuple[bool, str]:
        """
        Warm-up initialization using >=3 consecutive 2D pixel observations and
        gravity-constrained ballistic fitting (GravityTrajectoryFitter).
        Propagates the fitted state and covariance to the final observation timestamp.
        """
        ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        uv = np.asarray(pixels_uv, dtype=np.float64).reshape(-1, 2)
        if len(ts) < 3 or len(ts) != len(uv):
            return False, "Need at least 3 matched timestamps and pixel observations."

        cam = camera_model
        if cam is None:
            cam = CameraModel(
                camera_matrix=self.K,
                dist_coeffs=self.dist,
                rvec=self.rvec,
                tvec=self.tvec,
                resolution=resolution,
            )

        g_val = self.gravity if gravity is None else float(gravity)
        fitter = GravityTrajectoryFitter(
            gravity=g_val,
            min_observations=3,
            min_time_span_s=0.02,
            max_reproj_rmse_px=35.0,
            max_landing_std_m=25.0,
        )
        fit_res = fitter.fit_from_pixels(ts, uv, camera_model=cam, gravity=g_val)
        if not fit_res.success or fit_res.p0_world is None or fit_res.v0_world is None:
            return False, fit_res.failure_reason or fit_res.status

        dt_last = float(ts[-1] - fit_res.t_ref)
        g_vec = np.array([0.0, -g_val, 0.0], dtype=np.float64)
        p_last = fit_res.p0_world + fit_res.v0_world * dt_last + 0.5 * g_vec * (dt_last ** 2)
        v_last = fit_res.v0_world + g_vec * dt_last
        x_last = np.concatenate([p_last, v_last]).astype(np.float64)

        default_P = np.diag([0.01, 0.01, 0.01, 0.25, 0.25, 0.25]).astype(np.float64)
        if fit_res.param_cov is not None and np.all(np.isfinite(fit_res.param_cov)):
            F_prop = np.eye(6, dtype=np.float64)
            F_prop[0:3, 3:6] = dt_last * np.eye(3, dtype=np.float64)
            P_last = F_prop @ fit_res.param_cov @ F_prop.T
            P_last = 0.5 * (P_last + P_last.T)
            eigvals, eigvecs = np.linalg.eigh(P_last)
            if not np.all(np.isfinite(eigvals)):
                P_last = default_P
            else:
                eigvals_clamped = np.clip(eigvals, 1e-5, 25.0)
                P_last = (eigvecs * eigvals_clamped) @ eigvecs.T
                P_last = 0.5 * (P_last + P_last.T)
        else:
            P_last = default_P

        if len(ts) <= 7:
            P_last = P_last + np.diag([0.02, 0.02, 0.02, 0.40, 0.40, 0.40])
            P_last = 0.5 * (P_last + P_last.T)

        self.initialize(x_last, P_last, state=EkfState.FINE_ROI_TRACK)
        return True, "Initialized from ballistic warm-up"

    def soft_reset(self) -> None:
        """Reset EKF state cleanly back to COLD_SEARCH."""
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64)
        self.coast_count = 0
        self.initialized = False
        self.state = EkfState.COLD_SEARCH

    def pos_cov_trace(self) -> float:
        """Trace of 3x3 world position covariance block Tr(P_pos) in m^2."""
        return float(np.trace(self.P[:3, :3]))

    def build_transition_matrices(self, dt: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build discrete state transition F, control matrix B, and process noise Q_k."""
        dt_val = float(dt)
        if dt_val < 0.0:
            raise ValueError("dt must be non-negative.")

        I3 = np.eye(3, dtype=np.float64)
        F = np.eye(6, dtype=np.float64)
        F[0:3, 3:6] = dt_val * I3

        B = np.zeros((6, 3), dtype=np.float64)
        B[0:3, :] = 0.5 * (dt_val ** 2) * I3
        B[3:6, :] = dt_val * I3

        sa2 = self.sigma_a ** 2
        Q = np.zeros((6, 6), dtype=np.float64)
        Q[0:3, 0:3] = ((dt_val ** 4) / 4.0 * sa2) * I3
        Q[0:3, 3:6] = ((dt_val ** 3) / 2.0 * sa2) * I3
        Q[3:6, 0:3] = ((dt_val ** 3) / 2.0 * sa2) * I3
        Q[3:6, 3:6] = ((dt_val ** 2) * sa2) * I3
        return F, B, Q

    def predict(self, dt: float) -> np.ndarray:
        """Advance ballistic state and prior covariance by dt seconds."""
        F, B, Q = self.build_transition_matrices(dt)
        self.x = F @ self.x + B @ self.g
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        return self.x.copy()

    def compute_measurement_jacobian(
        self,
        x: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Compute analytical 2x6 measurement Jacobian H_k = [dh/dPc * R, 0_{2x3}],
        predicted dimensionless normalized coordinates z_pred = [Xc/Zc, Yc/Zc],
        and camera depth Zc.
        """
        x_vec = self.x if x is None else np.asarray(x, dtype=np.float64).reshape(6)
        P_c = self.R @ x_vec[0:3].reshape(3, 1) + self.tvec
        Xc = float(P_c[0, 0])
        Yc = float(P_c[1, 0])
        Zc = float(P_c[2, 0])

        if abs(Zc) < 1e-9:
            Zc_safe = 1e-9 if Zc >= 0.0 else -1e-9
        else:
            Zc_safe = Zc

        z_pred = np.array([Xc / Zc_safe, Yc / Zc_safe], dtype=np.float64)
        dh_dPc = np.array(
            [
                [1.0 / Zc_safe, 0.0, -Xc / (Zc_safe ** 2)],
                [0.0, 1.0 / Zc_safe, -Yc / (Zc_safe ** 2)],
            ],
            dtype=np.float64,
        )
        H = np.zeros((2, 6), dtype=np.float64)
        H[:, 0:3] = dh_dPc @ self.R
        return H, z_pred, float(Zc)

    def project_state(
        self,
        x: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Project 3D state position into distorted pixel (u, v), normalized (x_n, y_n), and depth Zc."""
        x_vec = self.x if x is None else np.asarray(x, dtype=np.float64).reshape(6)
        _, z_pred, Zc = self.compute_measurement_jacobian(x_vec)
        proj, _ = cv2.projectPoints(
            x_vec[0:3].reshape(1, 1, 3),
            self.rvec,
            self.tvec,
            self.K,
            self.dist,
        )
        uv = proj.reshape(2).astype(np.float64)
        return uv, z_pred, Zc

    def predict_pixel_velocity(self, x: Optional[np.ndarray] = None) -> np.ndarray:
        """Predict 2D pixel velocity [v_u, v_v]^T (px/s) via Jacobian chain rule."""
        x_vec = self.x if x is None else np.asarray(x, dtype=np.float64).reshape(6)
        H, _, Zc = self.compute_measurement_jacobian(x_vec)
        if Zc <= self.min_depth_m:
            return np.zeros(2, dtype=np.float64)
        v_norm = H[:, 0:3] @ x_vec[3:6]
        return np.array([self.fx * v_norm[0], self.fy * v_norm[1]], dtype=np.float64)

    def project_covariance_to_pixels(
        self,
        P: Optional[np.ndarray] = None,
        x: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Project 3D position covariance block into 2x2 image pixel covariance (px^2)."""
        P_mat = self.P if P is None else np.asarray(P, dtype=np.float64).reshape(6, 6)
        H, _, Zc = self.compute_measurement_jacobian(x)
        if Zc <= self.min_depth_m:
            return np.diag([1e4, 1e4]).astype(np.float64)
        J_pix = np.diag([self.fx, self.fy]) @ H[:, 0:3]
        P_img = J_pix @ P_mat[0:3, 0:3] @ J_pix.T
        return 0.5 * (P_img + P_img.T)

    def compute_adaptive_gate(self, sigma_pix_curr: Optional[float] = None) -> float:
        """Noise-adaptive chi-squared Mahalanobis threshold gamma_gate(sigma_pix)."""
        sp = self.sigma_pix if sigma_pix_curr is None else float(sigma_pix_curr)
        return self.chi2_base_gate * (1.0 + self.adapt_gain * max(0.0, sp - 2.0))

    def update_detailed(
        self,
        u_px: float,
        v_px: float,
        sigma_pix_curr: Optional[float] = None,
    ) -> EkfUpdateResult:
        """
        Perform undistorted normalized measurement update with adaptive Mahalanobis
        gating and Joseph-form numerical covariance stabilization.
        """
        sp = self.sigma_pix if sigma_pix_curr is None else float(sigma_pix_curr)
        gamma_gate = self.compute_adaptive_gate(sp)

        if not (math.isfinite(float(u_px)) and math.isfinite(float(v_px))):
            return EkfUpdateResult(
                accepted=False,
                reason="Non-finite pixel measurement",
                d_m_sq=None,
                gamma_gate=gamma_gate,
                innovation=None,
                S=None,
                K_gain=None,
                state=self.state,
            )

        H, z_pred, Zc = self.compute_measurement_jacobian()
        if Zc <= self.min_depth_m:
            return EkfUpdateResult(
                accepted=False,
                reason=f"Target behind camera (Zc={Zc:.3f}m)",
                d_m_sq=None,
                gamma_gate=gamma_gate,
                innovation=None,
                S=None,
                K_gain=None,
                state=self.state,
            )

        pt = np.array([[float(u_px), float(v_px)]], dtype=np.float64)
        z = _undistort_points_high_precision(pt, self.K, self.dist)[0]
        y = z - z_pred

        R_cov = np.diag([(sp ** 2) / (self.fx ** 2), (sp ** 2) / (self.fy ** 2)]).astype(np.float64)
        S = H @ self.P @ H.T + R_cov
        S = 0.5 * (S + S.T)

        try:
            d_m_sq = float(y.T @ np.linalg.solve(S, y))
        except np.linalg.LinAlgError:
            return EkfUpdateResult(
                accepted=False,
                reason="Singular innovation covariance S",
                d_m_sq=None,
                gamma_gate=gamma_gate,
                innovation=y,
                S=S,
                K_gain=None,
                state=self.state,
            )

        if not math.isfinite(d_m_sq) or d_m_sq > gamma_gate:
            return EkfUpdateResult(
                accepted=False,
                reason=f"Mahalanobis gate rejected: {d_m_sq:.2f} > {gamma_gate:.2f}",
                d_m_sq=d_m_sq,
                gamma_gate=gamma_gate,
                innovation=y,
                S=S,
                K_gain=None,
                state=self.state,
            )

        # Solve S K^T = H P  => K = P H^T S^{-1} without explicit matrix inversion
        K_gain = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K_gain @ y
        I6 = np.eye(6, dtype=np.float64)
        IKH = I6 - K_gain @ H
        # Joseph stabilized covariance update
        self.P = IKH @ self.P @ IKH.T + K_gain @ R_cov @ K_gain.T
        self.P = 0.5 * (self.P + self.P.T)
        self.coast_count = 0
        self.initialized = True
        self.state = EkfState.FINE_ROI_TRACK

        return EkfUpdateResult(
            accepted=True,
            reason="Updated",
            d_m_sq=d_m_sq,
            gamma_gate=gamma_gate,
            innovation=y,
            S=S,
            K_gain=K_gain,
            state=self.state,
        )

    def update(
        self,
        u_px: float,
        v_px: float,
        sigma_pix_curr: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """Standard (accepted, reason) wrapper around update_detailed."""
        res = self.update_detailed(u_px, v_px, sigma_pix_curr=sigma_pix_curr)
        return res.accepted, res.reason

    def coast(self) -> Tuple[bool, str]:
        """
        Register one missed detection frame under inertial ballistic coasting.
        Triggers safe soft reset if coast_count > max_coast_frames or Tr(P_pos) diverges.
        """
        self.coast_count += 1
        self.state = EkfState.COASTING_DEGRADED
        if self.coast_count > self.max_coast_frames or self.pos_cov_trace() > self.pos_trace_reset_threshold:
            self.soft_reset()
            return False, "Soft reset triggered"
        return True, f"Coasting frame {self.coast_count}/{self.max_coast_frames}"

    def predict_landing(self, ground_y: float = 0.0) -> Optional[Tuple[np.ndarray, float]]:
        """
        Analytically predict ground impact point (X_land, ground_y, Z_land) and
        time-to-impact dt_land >= 0 from current EKF state.
        """
        if not self.initialized:
            return None
        y0 = float(self.x[1])
        vy = float(self.x[4])
        # y(dt) = y0 + vy * dt - 0.5 * g * dt^2 = ground_y
        # => 0.5 * g * dt^2 - vy * dt + (ground_y - y0) = 0
        a = 0.5 * self.gravity
        b = -vy
        c = float(ground_y) - y0
        disc = b * b - 4.0 * a * c
        if disc < 0.0:
            return None
        sqrt_disc = math.sqrt(disc)
        roots = [(-b + sqrt_disc) / (2.0 * a), (-b - sqrt_disc) / (2.0 * a)]
        pos_roots = [r for r in roots if r >= 0.0]
        if not pos_roots:
            return None
        # Impact occurs as ball descends (Vy - g*dt < 0); pick descending root if available
        dt_land = max(pos_roots)
        p_land = self.x[0:3] + self.x[3:6] * dt_land + 0.5 * self.g * (dt_land ** 2)
        p_land[1] = float(ground_y)
        return p_land.astype(np.float64), float(dt_land)
