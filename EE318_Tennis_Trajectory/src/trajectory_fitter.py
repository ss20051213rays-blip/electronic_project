"""
Gravity-constrained monocular 3D trajectory fitting & gravity diagnostic module (Stage 4).

Implements:
- Stage A: Closed-form linear least-squares initialization from 3D viewing rays & gravity.
- Stage B: Nonlinear Levenberg-Marquardt refinement minimizing 2D undistorted pixel
  reprojection error (when calibrated CameraModel is provided) or 2D ray tangent-plane
  angular error (pure-ray / multi-camera mode), using analytical Jacobians in pure NumPy.
- Exact ground-plane (Y_w = ground_y) intersection, first-order covariance propagation
  to (X_land, Z_land) and t_land, and 95% confidence ellipse extraction.
- Strict geometric degeneracy & failure gating (never fabricates fake landing points).
- Step 6 diagnostic fitting with gravity g as an unknown parameter (supporting height/impact
  timestamp anchor, known ground landing point anchor, or multi-camera baseline, while
  explicitly detecting static monocular scale ambiguity when unanchored).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from src.camera_geometry import CameraModel, ObservationRay
except ImportError:
    from camera_geometry import CameraModel, ObservationRay


STANDARD_GRAVITY = 9.81
CHI2_2DOF_95 = 5.991464547107979


class FitStatus:
    """Standardized fitting & diagnostic status codes."""

    SUCCESS = "SUCCESS"
    INSUFFICIENT_OBSERVATIONS = "INSUFFICIENT_OBSERVATIONS"
    INSUFFICIENT_TIME_SPAN = "INSUFFICIENT_TIME_SPAN"
    DEGENERATE_GEOMETRY = "DEGENERATE_GEOMETRY"
    INVALID_DEPTH = "INVALID_DEPTH"
    EXCESSIVE_RESIDUAL = "EXCESSIVE_RESIDUAL"
    NO_GROUND_INTERSECTION = "NO_GROUND_INTERSECTION"
    NUMERICAL_INSTABILITY = "NUMERICAL_INSTABILITY"
    SCALE_AMBIGUOUS = "SCALE_AMBIGUOUS"


@dataclass
class TrajectoryFitResult:
    """Structured result of gravity-constrained 3D ballistic trajectory fitting."""

    success: bool
    status: str
    failure_reason: Optional[str] = None

    t_ref: float = 0.0
    gravity: float = STANDARD_GRAVITY
    ground_y: float = 0.0

    p0_world: Optional[np.ndarray] = None  # (3,) at t = t_ref
    v0_world: Optional[np.ndarray] = None  # (3,) at t = t_ref
    landing_point: Optional[np.ndarray] = None  # (3,) [X_land, ground_y, Z_land]
    landing_time: Optional[float] = None
    landing_velocity: Optional[np.ndarray] = None  # (3,)

    num_observations: int = 0
    num_valid_observations: int = 0
    time_span_s: float = 0.0

    ray_rmse_m: Optional[float] = None
    angular_rmse_rad: Optional[float] = None
    reproj_rmse_px: Optional[float] = None
    reproj_max_px: Optional[float] = None

    condition_number_linear: Optional[float] = None
    condition_number_jacobian: Optional[float] = None

    param_cov: Optional[np.ndarray] = None  # (6, 6) covariance of [p0, v0]
    landing_cov: Optional[np.ndarray] = None  # (2, 2) covariance of [X_land, Z_land]
    landing_std_m: Optional[float] = None  # sqrt(trace(landing_cov))
    landing_time_std_s: Optional[float] = None
    confidence_ellipse_95: Optional[Dict[str, object]] = None

    lm_iterations: int = 0

    def position_at(self, t: float | np.ndarray) -> Optional[np.ndarray]:
        """Evaluate fitted 3D world position(s) at timestamp(s) t."""
        if not self.success or self.p0_world is None or self.v0_world is None:
            return None
        dt = np.asarray(t, dtype=np.float64) - self.t_ref
        g_vec = np.array([0.0, -self.gravity, 0.0], dtype=np.float64)
        if dt.ndim == 0:
            return self.p0_world + self.v0_world * float(dt) + 0.5 * g_vec * (float(dt) ** 2)
        dt_col = dt.reshape(-1, 1)
        return self.p0_world + self.v0_world * dt_col + 0.5 * g_vec * (dt_col ** 2)

    def velocity_at(self, t: float | np.ndarray) -> Optional[np.ndarray]:
        """Evaluate fitted 3D world velocity at timestamp(s) t."""
        if not self.success or self.v0_world is None:
            return None
        dt = np.asarray(t, dtype=np.float64) - self.t_ref
        g_vec = np.array([0.0, -self.gravity, 0.0], dtype=np.float64)
        if dt.ndim == 0:
            return self.v0_world + g_vec * float(dt)
        return self.v0_world + g_vec * dt.reshape(-1, 1)

    def to_dict(self) -> Dict[str, object]:
        """Serialize to JSON-compatible dictionary."""
        return {
            "success": self.success,
            "status": self.status,
            "failure_reason": self.failure_reason,
            "t_ref": self.t_ref,
            "gravity": self.gravity,
            "ground_y": self.ground_y,
            "p0_world": self.p0_world.tolist() if self.p0_world is not None else None,
            "v0_world": self.v0_world.tolist() if self.v0_world is not None else None,
            "landing_point": self.landing_point.tolist() if self.landing_point is not None else None,
            "landing_time": self.landing_time,
            "landing_velocity": (
                self.landing_velocity.tolist() if self.landing_velocity is not None else None
            ),
            "num_observations": self.num_observations,
            "num_valid_observations": self.num_valid_observations,
            "time_span_s": self.time_span_s,
            "ray_rmse_m": self.ray_rmse_m,
            "angular_rmse_rad": self.angular_rmse_rad,
            "reproj_rmse_px": self.reproj_rmse_px,
            "reproj_max_px": self.reproj_max_px,
            "condition_number_linear": self.condition_number_linear,
            "condition_number_jacobian": self.condition_number_jacobian,
            "landing_cov": self.landing_cov.tolist() if self.landing_cov is not None else None,
            "landing_std_m": self.landing_std_m,
            "landing_time_std_s": self.landing_time_std_s,
            "confidence_ellipse_95": self.confidence_ellipse_95,
            "lm_iterations": self.lm_iterations,
        }


@dataclass
class GravityDiagnosticResult:
    """Structured result of Step 6 diagnostic fitting with gravity g as an unknown."""

    success: bool
    status: str
    failure_reason: Optional[str] = None
    anchor_mode: str = "none"

    gravity_est: Optional[float] = None
    gravity_std: Optional[float] = None
    gravity_ref: float = STANDARD_GRAVITY
    relative_error_pct: Optional[float] = None
    within_tolerance: bool = False
    tolerance_pct: float = 5.0

    t_ref: float = 0.0
    p0_world: Optional[np.ndarray] = None
    v0_world: Optional[np.ndarray] = None
    landing_point: Optional[np.ndarray] = None
    landing_time: Optional[float] = None

    num_valid_observations: int = 0
    reproj_rmse_px: Optional[float] = None
    angular_rmse_rad: Optional[float] = None
    diagnostic_hints: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "success": self.success,
            "status": self.status,
            "failure_reason": self.failure_reason,
            "anchor_mode": self.anchor_mode,
            "gravity_est": self.gravity_est,
            "gravity_std": self.gravity_std,
            "gravity_ref": self.gravity_ref,
            "relative_error_pct": self.relative_error_pct,
            "within_tolerance": self.within_tolerance,
            "tolerance_pct": self.tolerance_pct,
            "t_ref": self.t_ref,
            "p0_world": self.p0_world.tolist() if self.p0_world is not None else None,
            "v0_world": self.v0_world.tolist() if self.v0_world is not None else None,
            "landing_point": self.landing_point.tolist() if self.landing_point is not None else None,
            "landing_time": self.landing_time,
            "num_valid_observations": self.num_valid_observations,
            "reproj_rmse_px": self.reproj_rmse_px,
            "angular_rmse_rad": self.angular_rmse_rad,
            "diagnostic_hints": list(self.diagnostic_hints),
        }


def _build_ray_tangent_bases(directions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    For each unit direction d_i (N, 3), construct two orthonormal tangent vectors
    u1_i, u2_i such that (u1_i, u2_i, d_i) forms a right-handed orthonormal frame.
    """
    n = len(directions)
    u1 = np.empty((n, 3), dtype=np.float64)
    u2 = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        d = directions[i]
        # Pick reference axis least aligned with d
        if abs(d[0]) < 0.8:
            ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        e1 = np.cross(d, ref)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        e2 /= np.linalg.norm(e2)
        u1[i] = e1
        u2[i] = e2
    return u1, u2


def _compute_confidence_ellipse_95(
    center_xz: Tuple[float, float],
    cov_xz: np.ndarray,
) -> Dict[str, object]:
    """Compute 95% confidence ellipse parameters from a 2x2 symmetric PSD covariance matrix."""
    sym = 0.5 * (cov_xz + cov_xz.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    # Sort descending
    order = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]

    semi_major = float(np.sqrt(CHI2_2DOF_95 * eigvals[0]))
    semi_minor = float(np.sqrt(CHI2_2DOF_95 * eigvals[1]))
    major_vec = eigvecs[:, 0]
    angle_rad = float(np.arctan2(major_vec[1], major_vec[0]))
    return {
        "center_xz": [float(center_xz[0]), float(center_xz[1])],
        "semi_major_m": semi_major,
        "semi_minor_m": semi_minor,
        "angle_rad": angle_rad,
    }


def _svd_solve_and_cov_factor(
    J: np.ndarray,
    rcond: float = 1e-12,
) -> Tuple[float, np.ndarray]:
    """
    Compute condition number and (J.T @ J)^(-1) via SVD without forming normal equations.
    Returns: (cond_number, inv_jtj)
    """
    _, s, vt = np.linalg.svd(J, full_matrices=False)
    if len(s) == 0 or s[0] <= 0.0 or s[-1] <= rcond * s[0]:
        return float("inf"), np.full((J.shape[1], J.shape[1]), np.nan, dtype=np.float64)
    cond = float(s[0] / s[-1])
    inv_s2 = 1.0 / (s * s)
    inv_jtj = (vt.T * inv_s2) @ vt
    return cond, inv_jtj


def _extract_valid_rays(
    rays: Sequence[ObservationRay],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[str]]:
    """
    Validate and extract parallel arrays (timestamps, origins, directions, uv) from rays.
    Returns (t, origins, dirs, uv, error_msg).
    """
    if len(rays) == 0:
        return None, None, None, None, "Empty ray list."

    ts = np.empty(len(rays), dtype=np.float64)
    origins = np.empty((len(rays), 3), dtype=np.float64)
    dirs = np.empty((len(rays), 3), dtype=np.float64)
    uv = np.empty((len(rays), 2), dtype=np.float64)

    for i, ray in enumerate(rays):
        ts[i] = float(ray.t)
        origins[i] = np.asarray(ray.origin_world, dtype=np.float64).reshape(3)
        d = np.asarray(ray.direction_world, dtype=np.float64).reshape(3)
        d_norm = float(np.linalg.norm(d))
        if not np.isfinite(d_norm) or d_norm < 1e-9:
            return None, None, None, None, f"Ray {i} has zero or non-finite direction."
        dirs[i] = d / d_norm
        uv[i, 0] = float(ray.u)
        uv[i, 1] = float(ray.v)

    if not (
        np.all(np.isfinite(ts))
        and np.all(np.isfinite(origins))
        and np.all(np.isfinite(dirs))
    ):
        return None, None, None, None, "Non-finite (NaN/Inf) value found in ray observations."

    # Sort by timestamp stably
    order = np.argsort(ts, kind="mergesort")
    return ts[order], origins[order], dirs[order], uv[order], None


class GravityTrajectoryFitter:
    """
    Multi-frame monocular 3D trajectory solver with constant-gravity physical constraint.
    """

    def __init__(
        self,
        gravity: float = STANDARD_GRAVITY,
        ground_y: float = 0.0,
        min_observations: int = 4,
        min_time_span_s: float = 0.05,
        max_condition_number: float = 1e5,
        max_reproj_rmse_px: float = 25.0,
        max_angular_rmse_rad: float = 0.05,
        min_depth_m: float = 0.05,
        max_depth_m: float = 200.0,
        min_impact_vy_mps: float = 0.05,
        max_flight_time_s: float = 15.0,
        max_landing_std_m: float = 5.0,
        lm_max_iters: int = 40,
    ) -> None:
        if gravity <= 0.0:
            raise ValueError("gravity must be strictly positive.")
        self.gravity = float(gravity)
        self.ground_y = float(ground_y)
        self.min_observations = int(min_observations)
        self.min_time_span_s = float(min_time_span_s)
        self.max_condition_number = float(max_condition_number)
        self.max_reproj_rmse_px = float(max_reproj_rmse_px)
        self.max_angular_rmse_rad = float(max_angular_rmse_rad)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.min_impact_vy_mps = float(min_impact_vy_mps)
        self.max_flight_time_s = float(max_flight_time_s)
        self.max_landing_std_m = float(max_landing_std_m)
        self.lm_max_iters = int(lm_max_iters)

    # ------------------------------------------------------------------
    # Public Entry Points
    # ------------------------------------------------------------------

    def fit_from_pixels(
        self,
        timestamps: Sequence[float] | np.ndarray,
        pixels_uv: np.ndarray,
        camera_model: CameraModel,
        gravity: Optional[float] = None,
        ground_y: Optional[float] = None,
        assumed_pixel_noise_std: Optional[float] = None,
    ) -> TrajectoryFitResult:
        """Convert 2D distorted pixels via camera_model into 3D rays and fit trajectory."""
        ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        uv = np.asarray(pixels_uv, dtype=np.float64).reshape(-1, 2)
        if len(ts) != len(uv):
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.NUMERICAL_INSTABILITY,
                failure_reason=f"Length mismatch: timestamps ({len(ts)}) != pixels_uv ({len(uv)}).",
                num_observations=len(ts),
            )
        if not (np.all(np.isfinite(ts)) and np.all(np.isfinite(uv))):
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.NUMERICAL_INSTABILITY,
                failure_reason="Non-finite (NaN/Inf) value in timestamps or pixels_uv.",
                num_observations=len(ts),
            )
        rays = camera_model.observations_to_rays(ts, uv)
        return self.fit_from_rays(
            rays=rays,
            camera_model=camera_model,
            gravity=gravity,
            ground_y=ground_y,
            assumed_noise_std=assumed_pixel_noise_std,
        )

    def fit_from_csv(
        self,
        csv_path: str | Path,
        camera_model: CameraModel,
        min_conf: float = 0.0,
        time_window: Optional[Tuple[float, float]] = None,
        gravity: Optional[float] = None,
        ground_y: Optional[float] = None,
    ) -> TrajectoryFitResult:
        """
        Read a Stage 2 standard 7-column detection CSV (frame,t,u,v,conf,status,detector_version)
        and fit the 3D gravity-constrained trajectory.
        """
        ts_list: List[float] = []
        uv_list: List[Tuple[float, float]] = []
        total_rows = 0

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                total_rows += 1
                status = (row.get("status") or "").strip().lower()
                if status and status != "detected":
                    continue
                u_str = (row.get("u") or "").strip()
                v_str = (row.get("v") or "").strip()
                t_str = (row.get("t") or "").strip()
                if not u_str or not v_str or not t_str:
                    continue
                conf_str = (row.get("conf") or "").strip()
                conf_val = float(conf_str) if conf_str else 0.0
                if conf_val < min_conf:
                    continue
                t_val = float(t_str)
                if time_window is not None:
                    if t_val < time_window[0] or t_val > time_window[1]:
                        continue
                ts_list.append(t_val)
                uv_list.append((float(u_str), float(v_str)))

        if len(ts_list) == 0:
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.INSUFFICIENT_OBSERVATIONS,
                failure_reason="No valid 'detected' observations found in CSV.",
                num_observations=total_rows,
                num_valid_observations=0,
            )

        res = self.fit_from_pixels(
            timestamps=np.asarray(ts_list, dtype=np.float64),
            pixels_uv=np.asarray(uv_list, dtype=np.float64),
            camera_model=camera_model,
            gravity=gravity,
            ground_y=ground_y,
        )
        res.num_observations = total_rows
        return res

    def fit_from_rays(
        self,
        rays: Sequence[ObservationRay],
        camera_model: Optional[CameraModel] = None,
        gravity: Optional[float] = None,
        ground_y: Optional[float] = None,
        assumed_noise_std: Optional[float] = None,
    ) -> TrajectoryFitResult:
        """
        Fit 3D ballistic trajectory from ObservationRay sequence under constant gravity.

        Uses:
          1. Closed-form linear least squares minimizing 3D perpendicular ray distances.
          2. Levenberg-Marquardt nonlinear refinement minimizing 2D undistorted pixel
             reprojection error (single calibrated camera) or 2D ray angular error.
          3. Geometric conditioning, depth, residual, and ground-impact validation.
          4. Exact first-order covariance propagation to (X_land, Z_land) and t_land.
        """
        g = self.gravity if gravity is None else float(gravity)
        gy = self.ground_y if ground_y is None else float(ground_y)
        n_total = len(rays)

        if g <= 0.0:
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.NUMERICAL_INSTABILITY,
                failure_reason="Gravity must be strictly positive.",
                num_observations=n_total,
            )

        ts, origins, dirs, uv, err_msg = _extract_valid_rays(rays)
        if err_msg is not None or ts is None or origins is None or dirs is None or uv is None:
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.NUMERICAL_INSTABILITY
                if n_total > 0
                else FitStatus.INSUFFICIENT_OBSERVATIONS,
                failure_reason=err_msg,
                num_observations=n_total,
                num_valid_observations=0,
            )

        n_valid = len(ts)
        if n_valid < self.min_observations:
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.INSUFFICIENT_OBSERVATIONS,
                failure_reason=(
                    f"Need at least {self.min_observations} valid observations, got {n_valid}."
                ),
                num_observations=n_total,
                num_valid_observations=n_valid,
            )

        t_ref = float(ts[0])
        tau = ts - t_ref
        time_span = float(tau[-1])
        unique_t_count = int(len(np.unique(np.round(tau, 9))))
        if time_span < self.min_time_span_s or unique_t_count < self.min_observations:
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.INSUFFICIENT_TIME_SPAN,
                failure_reason=(
                    f"Time span {time_span:.4f}s (< {self.min_time_span_s:.4f}s) "
                    f"or distinct timestamps ({unique_t_count}) insufficient."
                ),
                t_ref=t_ref,
                gravity=g,
                ground_y=gy,
                num_observations=n_total,
                num_valid_observations=n_valid,
                time_span_s=time_span,
            )

        # ---- Stage A: Closed-Form Linear Ray-Distance Least Squares ----
        g_vec = np.array([0.0, -g, 0.0], dtype=np.float64)
        u_time = tau / time_span  # normalized time in [0, 1]

        A_lin = np.empty((3 * n_valid, 6), dtype=np.float64)
        b_lin = np.empty(3 * n_valid, dtype=np.float64)
        eye3 = np.eye(3, dtype=np.float64)

        for i in range(n_valid):
            d = dirs[i]
            P_perp = eye3 - np.outer(d, d)
            A_lin[3 * i : 3 * i + 3, 0:3] = P_perp
            A_lin[3 * i : 3 * i + 3, 3:6] = u_time[i] * P_perp
            b_lin[3 * i : 3 * i + 3] = P_perp @ (origins[i] - 0.5 * g_vec * (tau[i] ** 2))

        _, s_lin, vt_lin = np.linalg.svd(A_lin, full_matrices=False)
        if len(s_lin) < 6 or s_lin[0] <= 1e-12 or s_lin[-1] <= 1e-12 * s_lin[0]:
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.DEGENERATE_GEOMETRY,
                failure_reason="Rank-deficient ray geometry (singular linear design matrix).",
                t_ref=t_ref,
                gravity=g,
                ground_y=gy,
                num_observations=n_total,
                num_valid_observations=n_valid,
                time_span_s=time_span,
                condition_number_linear=float("inf"),
            )

        cond_lin = float(s_lin[0] / s_lin[-1])
        if cond_lin > self.max_condition_number:
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.DEGENERATE_GEOMETRY,
                failure_reason=(
                    f"Ill-conditioned linear ray geometry: cond={cond_lin:.2e} "
                    f"> max {self.max_condition_number:.2e}."
                ),
                t_ref=t_ref,
                gravity=g,
                ground_y=gy,
                num_observations=n_total,
                num_valid_observations=n_valid,
                time_span_s=time_span,
                condition_number_linear=cond_lin,
            )

        # Solve A_lin @ q = b_lin via SVD
        q_init, _, _, _ = np.linalg.lstsq(A_lin, b_lin, rcond=None)
        if not np.all(np.isfinite(q_init)):
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.NUMERICAL_INSTABILITY,
                failure_reason="Non-finite linear least squares solution.",
                t_ref=t_ref,
                gravity=g,
                ground_y=gy,
                num_observations=n_total,
                num_valid_observations=n_valid,
                time_span_s=time_span,
                condition_number_linear=cond_lin,
            )

        # Check linear initialization depths before LM refinement
        p0_init = q_init[0:3]
        v0_init = q_init[3:6] / time_span
        pts_init = p0_init + np.outer(tau, v0_init) + 0.5 * np.outer(tau ** 2, g_vec)
        depths_init = np.einsum("ij,ij->i", pts_init - origins, dirs)
        if np.any(depths_init <= 1e-3):
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.INVALID_DEPTH,
                failure_reason=(
                    f"Linear initialization yields non-positive ray depth "
                    f"(min depth={float(np.min(depths_init)):.4f} m)."
                ),
                t_ref=t_ref,
                gravity=g,
                ground_y=gy,
                num_observations=n_total,
                num_valid_observations=n_valid,
                time_span_s=time_span,
                condition_number_linear=cond_lin,
            )

        # ---- Stage B: Nonlinear Levenberg-Marquardt Refinement ----
        use_pixel_space = (
            camera_model is not None
            and np.all(np.isfinite(uv))
            and np.allclose(origins, camera_model.camera_center_world, atol=1e-6)
        )

        if use_pixel_space and camera_model is not None:
            uv_ideal = camera_model.undistort_to_pixels(uv)
            q_opt, res_vec, J_scaled, lm_iters = self._refine_lm_pixel(
                q_init=q_init,
                tau=tau,
                u_time=u_time,
                g_vec=g_vec,
                uv_ideal=uv_ideal,
                camera_model=camera_model,
            )
        else:
            u1_basis, u2_basis = _build_ray_tangent_bases(dirs)
            q_opt, res_vec, J_scaled, lm_iters = self._refine_lm_angular(
                q_init=q_init,
                tau=tau,
                u_time=u_time,
                g_vec=g_vec,
                origins=origins,
                dirs=dirs,
                u1_basis=u1_basis,
                u2_basis=u2_basis,
            )

        if q_opt is None or res_vec is None or J_scaled is None or not np.all(np.isfinite(q_opt)):
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.NUMERICAL_INSTABILITY,
                failure_reason="Nonlinear LM refinement diverged or encountered invalid depth.",
                t_ref=t_ref,
                gravity=g,
                ground_y=gy,
                num_observations=n_total,
                num_valid_observations=n_valid,
                time_span_s=time_span,
                condition_number_linear=cond_lin,
                lm_iterations=lm_iters,
            )

        p0_opt = q_opt[0:3].copy()
        v0_opt = (q_opt[3:6] / time_span).copy()

        # ---- Post-fit Metrics & Physical Gating ----
        pts_opt = p0_opt + np.outer(tau, v0_opt) + 0.5 * np.outer(tau ** 2, g_vec)
        rel_w = pts_opt - origins
        depths_opt = np.einsum("ij,ij->i", rel_w, dirs)
        if np.any(depths_opt < self.min_depth_m) or np.any(depths_opt > self.max_depth_m):
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.INVALID_DEPTH,
                failure_reason=(
                    f"Fitted depth out of valid range [{self.min_depth_m}, {self.max_depth_m}] m "
                    f"(min={float(np.min(depths_opt)):.3f} m, max={float(np.max(depths_opt)):.3f} m)."
                ),
                t_ref=t_ref,
                gravity=g,
                ground_y=gy,
                num_observations=n_total,
                num_valid_observations=n_valid,
                time_span_s=time_span,
                condition_number_linear=cond_lin,
                lm_iterations=lm_iters,
            )

        # 3D perpendicular ray distance RMSE
        proj_along = depths_opt[:, None] * dirs
        perp_vecs = rel_w - proj_along
        perp_dists = np.linalg.norm(perp_vecs, axis=1)
        ray_rmse_m = float(np.sqrt(np.mean(perp_dists ** 2)))

        # Angular ray RMSE (radians) via numerically stable atan2(||perp||, depth)
        angles_rad = np.arctan2(perp_dists, np.maximum(depths_opt, 1e-12))
        angular_rmse_rad = float(np.sqrt(np.mean(angles_rad ** 2)))

        # Actual distorted 2D pixel reprojection RMSE via cv2.projectPoints (if camera available)
        reproj_rmse_px: Optional[float] = None
        reproj_max_px: Optional[float] = None
        if camera_model is not None and np.all(np.isfinite(uv)):
            proj_uv = camera_model.project_points(pts_opt)
            pix_errs = np.linalg.norm(proj_uv - uv, axis=1)
            reproj_rmse_px = float(np.sqrt(np.mean(pix_errs ** 2)))
            reproj_max_px = float(np.max(pix_errs))

        # Jacobian conditioning & covariance matrix
        cond_jac, inv_jtj_scaled = _svd_solve_and_cov_factor(J_scaled)
        if not np.isfinite(cond_jac) or cond_jac > self.max_condition_number:
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.DEGENERATE_GEOMETRY,
                failure_reason=(
                    f"Ill-conditioned nonlinear Jacobian: cond={cond_jac:.2e} "
                    f"> max {self.max_condition_number:.2e}."
                ),
                t_ref=t_ref,
                gravity=g,
                ground_y=gy,
                num_observations=n_total,
                num_valid_observations=n_valid,
                time_span_s=time_span,
                ray_rmse_m=ray_rmse_m,
                angular_rmse_rad=angular_rmse_rad,
                reproj_rmse_px=reproj_rmse_px,
                reproj_max_px=reproj_max_px,
                condition_number_linear=cond_lin,
                condition_number_jacobian=cond_jac,
                lm_iterations=lm_iters,
            )

        # Residual gate
        if reproj_rmse_px is not None and reproj_rmse_px > self.max_reproj_rmse_px:
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.EXCESSIVE_RESIDUAL,
                failure_reason=(
                    f"Reprojection RMSE {reproj_rmse_px:.2f} px exceeds limit "
                    f"{self.max_reproj_rmse_px:.2f} px."
                ),
                t_ref=t_ref,
                gravity=g,
                ground_y=gy,
                num_observations=n_total,
                num_valid_observations=n_valid,
                time_span_s=time_span,
                ray_rmse_m=ray_rmse_m,
                angular_rmse_rad=angular_rmse_rad,
                reproj_rmse_px=reproj_rmse_px,
                reproj_max_px=reproj_max_px,
                condition_number_linear=cond_lin,
                condition_number_jacobian=cond_jac,
                lm_iterations=lm_iters,
            )

        if angular_rmse_rad > self.max_angular_rmse_rad:
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.EXCESSIVE_RESIDUAL,
                failure_reason=(
                    f"Angular ray RMSE {angular_rmse_rad:.5f} rad exceeds limit "
                    f"{self.max_angular_rmse_rad:.5f} rad."
                ),
                t_ref=t_ref,
                gravity=g,
                ground_y=gy,
                num_observations=n_total,
                num_valid_observations=n_valid,
                time_span_s=time_span,
                ray_rmse_m=ray_rmse_m,
                angular_rmse_rad=angular_rmse_rad,
                reproj_rmse_px=reproj_rmse_px,
                reproj_max_px=reproj_max_px,
                condition_number_linear=cond_lin,
                condition_number_jacobian=cond_jac,
                lm_iterations=lm_iters,
            )

        # ---- Ground Plane Intersection (Y_w = ground_y) ----
        y0 = float(p0_opt[1])
        vy0 = float(v0_opt[1])
        disc = vy0 * vy0 + 2.0 * g * (y0 - gy)
        if disc <= 0.0:
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.NO_GROUND_INTERSECTION,
                failure_reason=f"Trajectory never intersects ground plane Y_w={gy} (disc={disc:.4f}).",
                t_ref=t_ref,
                gravity=g,
                ground_y=gy,
                p0_world=p0_opt,
                v0_world=v0_opt,
                num_observations=n_total,
                num_valid_observations=n_valid,
                time_span_s=time_span,
                ray_rmse_m=ray_rmse_m,
                angular_rmse_rad=angular_rmse_rad,
                reproj_rmse_px=reproj_rmse_px,
                reproj_max_px=reproj_max_px,
                condition_number_linear=cond_lin,
                condition_number_jacobian=cond_jac,
                lm_iterations=lm_iters,
            )

        sqrt_disc = float(np.sqrt(disc))
        if sqrt_disc < self.min_impact_vy_mps:
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.NO_GROUND_INTERSECTION,
                failure_reason=(
                    f"Grazing ground impact (|Vy_land|={sqrt_disc:.4f} m/s "
                    f"< {self.min_impact_vy_mps:.4f} m/s)."
                ),
                t_ref=t_ref,
                gravity=g,
                ground_y=gy,
                p0_world=p0_opt,
                v0_world=v0_opt,
                num_observations=n_total,
                num_valid_observations=n_valid,
                time_span_s=time_span,
                ray_rmse_m=ray_rmse_m,
                angular_rmse_rad=angular_rmse_rad,
                reproj_rmse_px=reproj_rmse_px,
                reproj_max_px=reproj_max_px,
                condition_number_linear=cond_lin,
                condition_number_jacobian=cond_jac,
                lm_iterations=lm_iters,
            )

        tau_land = (vy0 + sqrt_disc) / g
        if tau_land <= 0.0 or tau_land > self.max_flight_time_s:
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.NO_GROUND_INTERSECTION,
                failure_reason=(
                    f"Landing time offset {tau_land:.4f} s outside valid range "
                    f"(0, {self.max_flight_time_s}] s."
                ),
                t_ref=t_ref,
                gravity=g,
                ground_y=gy,
                p0_world=p0_opt,
                v0_world=v0_opt,
                num_observations=n_total,
                num_valid_observations=n_valid,
                time_span_s=time_span,
                ray_rmse_m=ray_rmse_m,
                angular_rmse_rad=angular_rmse_rad,
                reproj_rmse_px=reproj_rmse_px,
                reproj_max_px=reproj_max_px,
                condition_number_linear=cond_lin,
                condition_number_jacobian=cond_jac,
                lm_iterations=lm_iters,
            )

        x_land = float(p0_opt[0] + v0_opt[0] * tau_land)
        z_land = float(p0_opt[2] + v0_opt[2] * tau_land)
        landing_point = np.array([x_land, gy, z_land], dtype=np.float64)
        landing_time = t_ref + tau_land
        landing_velocity = np.array(
            [float(v0_opt[0]), -sqrt_disc, float(v0_opt[2])], dtype=np.float64
        )

        # ---- Covariance Propagation to Landing Point & Time ----
        dof = max(1, 2 * n_valid - 6)
        ssr = float(np.dot(res_vec, res_vec))
        sigma2_emp = ssr / float(dof)
        if assumed_noise_std is not None and assumed_noise_std >= 0.0:
            sigma2_eff = max(sigma2_emp, float(assumed_noise_std) ** 2)
        else:
            sigma2_eff = sigma2_emp

        # Unscale parameter covariance from [p0, time_span * v0] back to [p0, v0]
        scale_vec = np.array(
            [1.0, 1.0, 1.0, 1.0 / time_span, 1.0 / time_span, 1.0 / time_span],
            dtype=np.float64,
        )
        inv_jtj_raw = (inv_jtj_scaled * scale_vec[:, None]) * scale_vec[None, :]
        param_cov = sigma2_eff * inv_jtj_raw
        param_cov = 0.5 * (param_cov + param_cov.T)

        # Implicit-function Jacobian of tau_land and [X_land, Z_land] w.r.t. [p0, v0]
        j_tau = np.array(
            [0.0, 1.0 / sqrt_disc, 0.0, 0.0, tau_land / sqrt_disc, 0.0],
            dtype=np.float64,
        )
        vx0 = float(v0_opt[0])
        vz0 = float(v0_opt[2])
        J_land = np.array(
            [
                [1.0, vx0 / sqrt_disc, 0.0, tau_land, vx0 * tau_land / sqrt_disc, 0.0],
                [0.0, vz0 / sqrt_disc, 1.0, 0.0, vz0 * tau_land / sqrt_disc, tau_land],
            ],
            dtype=np.float64,
        )

        landing_cov = J_land @ param_cov @ J_land.T
        landing_cov = 0.5 * (landing_cov + landing_cov.T)
        landing_var_trace = max(0.0, float(np.trace(landing_cov)))
        landing_std_m = float(np.sqrt(landing_var_trace))
        landing_time_var = max(0.0, float(j_tau @ param_cov @ j_tau.T))
        landing_time_std_s = float(np.sqrt(landing_time_var))
        ellipse_95 = _compute_confidence_ellipse_95((x_land, z_land), landing_cov)

        if landing_std_m > self.max_landing_std_m:
            return TrajectoryFitResult(
                success=False,
                status=FitStatus.DEGENERATE_GEOMETRY,
                failure_reason=(
                    f"Landing uncertainty {landing_std_m:.3f} m exceeds threshold "
                    f"{self.max_landing_std_m:.3f} m (weak geometric observability)."
                ),
                t_ref=t_ref,
                gravity=g,
                ground_y=gy,
                num_observations=n_total,
                num_valid_observations=n_valid,
                time_span_s=time_span,
                ray_rmse_m=ray_rmse_m,
                angular_rmse_rad=angular_rmse_rad,
                reproj_rmse_px=reproj_rmse_px,
                reproj_max_px=reproj_max_px,
                condition_number_linear=cond_lin,
                condition_number_jacobian=cond_jac,
                param_cov=param_cov,
                landing_cov=landing_cov,
                landing_std_m=landing_std_m,
                landing_time_std_s=landing_time_std_s,
                confidence_ellipse_95=ellipse_95,
                lm_iterations=lm_iters,
            )

        return TrajectoryFitResult(
            success=True,
            status=FitStatus.SUCCESS,
            failure_reason=None,
            t_ref=t_ref,
            gravity=g,
            ground_y=gy,
            p0_world=p0_opt,
            v0_world=v0_opt,
            landing_point=landing_point,
            landing_time=landing_time,
            landing_velocity=landing_velocity,
            num_observations=n_total,
            num_valid_observations=n_valid,
            time_span_s=time_span,
            ray_rmse_m=ray_rmse_m,
            angular_rmse_rad=angular_rmse_rad,
            reproj_rmse_px=reproj_rmse_px,
            reproj_max_px=reproj_max_px,
            condition_number_linear=cond_lin,
            condition_number_jacobian=cond_jac,
            param_cov=param_cov,
            landing_cov=landing_cov,
            landing_std_m=landing_std_m,
            landing_time_std_s=landing_time_std_s,
            confidence_ellipse_95=ellipse_95,
            lm_iterations=lm_iters,
        )

    # ------------------------------------------------------------------
    # Step 6: Diagnostic Fit with Gravity g as an Unknown Parameter
    # ------------------------------------------------------------------

    def fit_gravity_diagnostic_from_pixels(
        self,
        timestamps: Sequence[float] | np.ndarray,
        pixels_uv: np.ndarray,
        camera_model: CameraModel,
        anchor_time: Optional[float] = None,
        anchor_y: float = 0.0,
        known_landing_xz: Optional[Tuple[float, float]] = None,
        ground_y: Optional[float] = None,
        gravity_ref: float = STANDARD_GRAVITY,
        tolerance_pct: float = 5.0,
    ) -> GravityDiagnosticResult:
        """Convenience wrapper for Step 6 gravity diagnostic from raw pixels."""
        ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        uv = np.asarray(pixels_uv, dtype=np.float64).reshape(-1, 2)
        if len(ts) != len(uv) or not (np.all(np.isfinite(ts)) and np.all(np.isfinite(uv))):
            return GravityDiagnosticResult(
                success=False,
                status=FitStatus.NUMERICAL_INSTABILITY,
                failure_reason="Invalid or non-finite timestamps/pixels input.",
                gravity_ref=gravity_ref,
                tolerance_pct=tolerance_pct,
            )
        rays = camera_model.observations_to_rays(ts, uv)
        return self.fit_gravity_diagnostic(
            rays=rays,
            camera_model=camera_model,
            anchor_time=anchor_time,
            anchor_y=anchor_y,
            known_landing_xz=known_landing_xz,
            ground_y=ground_y,
            gravity_ref=gravity_ref,
            tolerance_pct=tolerance_pct,
        )

    def fit_gravity_diagnostic(
        self,
        rays: Sequence[ObservationRay],
        camera_model: Optional[CameraModel] = None,
        anchor_time: Optional[float] = None,
        anchor_y: float = 0.0,
        known_landing_xz: Optional[Tuple[float, float]] = None,
        ground_y: Optional[float] = None,
        gravity_ref: float = STANDARD_GRAVITY,
        tolerance_pct: float = 5.0,
    ) -> GravityDiagnosticResult:
        """
        Stage 4 Step 6: Diagnostic fit treating gravity magnitude g as an unknown parameter.

        Physical identifiability note:
        For a single static monocular camera, scaling (p0 - C_w, v0, g) by any lambda > 0
        leaves all projected 2D rays strictly unchanged (exact 1-DOF scale invariance).
        Therefore, breaking scale ambiguity requires one of:
          1. anchor_time (+ anchor_y, e.g. ground impact time with anchor_y=0.0);
          2. known_landing_xz (e.g. chalk/powder mark ground truth (X_gt, Z_gt) at ground_y);
          3. Multi-camera / moving-camera rays with non-zero optical-center baseline.
        If none is present on a static monocular camera, returns SCALE_AMBIGUOUS instead of
        fabricating an arbitrary gravity value.
        """
        gy = self.ground_y if ground_y is None else float(ground_y)
        ts, origins, dirs, uv, err_msg = _extract_valid_rays(rays)
        if err_msg is not None or ts is None or origins is None or dirs is None or uv is None:
            return GravityDiagnosticResult(
                success=False,
                status=FitStatus.NUMERICAL_INSTABILITY,
                failure_reason=err_msg,
                gravity_ref=gravity_ref,
                tolerance_pct=tolerance_pct,
            )

        n_valid = len(ts)
        if n_valid < max(4, self.min_observations):
            return GravityDiagnosticResult(
                success=False,
                status=FitStatus.INSUFFICIENT_OBSERVATIONS,
                failure_reason=f"Need at least {max(4, self.min_observations)} rays, got {n_valid}.",
                num_valid_observations=n_valid,
                gravity_ref=gravity_ref,
                tolerance_pct=tolerance_pct,
            )

        # Check whether rays come from a static single optical center or multiple positions
        origin_spread = float(np.max(np.linalg.norm(origins - origins[0], axis=1)))
        is_multi_camera = origin_spread > 0.1

        if anchor_time is not None:
            return self._diagnose_gravity_height_anchor(
                ts=ts,
                origins=origins,
                dirs=dirs,
                uv=uv,
                camera_model=camera_model,
                anchor_time=float(anchor_time),
                anchor_y=float(anchor_y),
                ground_y=gy,
                gravity_ref=gravity_ref,
                tolerance_pct=tolerance_pct,
            )

        if known_landing_xz is not None:
            return self._diagnose_gravity_landing_anchor(
                rays=rays,
                ts=ts,
                origins=origins,
                dirs=dirs,
                uv=uv,
                camera_model=camera_model,
                known_landing_xz=(float(known_landing_xz[0]), float(known_landing_xz[1])),
                ground_y=gy,
                gravity_ref=gravity_ref,
                tolerance_pct=tolerance_pct,
            )

        if is_multi_camera:
            return self._diagnose_gravity_multicamera(
                ts=ts,
                origins=origins,
                dirs=dirs,
                uv=uv,
                camera_model=camera_model,
                ground_y=gy,
                gravity_ref=gravity_ref,
                tolerance_pct=tolerance_pct,
            )

        return GravityDiagnosticResult(
            success=False,
            status=FitStatus.SCALE_AMBIGUOUS,
            failure_reason=(
                "Static monocular camera has exact 1-DOF scale invariance between (p0-Cw, v0, g). "
                "Provide anchor_time (e.g. bounce frame at Y_w=0) or known_landing_xz "
                "(e.g. measured powder mark) to break scale ambiguity."
            ),
            anchor_mode="none",
            num_valid_observations=n_valid,
            gravity_ref=gravity_ref,
            tolerance_pct=tolerance_pct,
            diagnostic_hints=[
                "Provide bounce/impact timestamp (anchor_time, anchor_y=0.0) or known landing point (known_landing_xz)."
            ],
        )

    # ------------------------------------------------------------------
    # Internal LM Solvers (Fixed Gravity)
    # ------------------------------------------------------------------

    def _refine_lm_pixel(
        self,
        q_init: np.ndarray,
        tau: np.ndarray,
        u_time: np.ndarray,
        g_vec: np.ndarray,
        uv_ideal: np.ndarray,
        camera_model: CameraModel,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], int]:
        """Levenberg-Marquardt minimizing undistorted 2D pixel reprojection error."""
        R = camera_model.R
        t_cam = camera_model.t
        fx, fy = camera_model.fx, camera_model.fy
        skew = float(camera_model.camera_matrix[0, 1])
        cx, cy = camera_model.cx, camera_model.cy
        n = len(tau)
        grav_term = 0.5 * np.outer(tau ** 2, g_vec)

        def eval_res_jac(q: np.ndarray):
            p0 = q[0:3]
            q1 = q[3:6]
            pts_w = p0 + np.outer(u_time, q1) + grav_term
            pts_c = (R @ pts_w.T).T + t_cam
            zc = pts_c[:, 2]
            if np.any(zc <= 1e-4):
                return None, None
            xc = pts_c[:, 0]
            yc = pts_c[:, 1]
            inv_z = 1.0 / zc
            inv_z2 = inv_z * inv_z

            u_pred = fx * xc * inv_z + skew * yc * inv_z + cx
            v_pred = fy * yc * inv_z + cy

            res = np.empty(2 * n, dtype=np.float64)
            res[0::2] = u_pred - uv_ideal[:, 0]
            res[1::2] = v_pred - uv_ideal[:, 1]

            J = np.empty((2 * n, 6), dtype=np.float64)
            # du/dp_c and dv/dp_c
            du_dpc = np.stack(
                [fx * inv_z, np.full(n, skew) * inv_z, -(fx * xc + skew * yc) * inv_z2],
                axis=1,
            )
            dv_dpc = np.stack(
                [np.zeros(n), fy * inv_z, -(fy * yc) * inv_z2],
                axis=1,
            )
            du_dpw = du_dpc @ R
            dv_dpw = dv_dpc @ R
            J[0::2, 0:3] = du_dpw
            J[0::2, 3:6] = du_dpw * u_time[:, None]
            J[1::2, 0:3] = dv_dpw
            J[1::2, 3:6] = dv_dpw * u_time[:, None]
            return res, J

        return self._run_lm_loop(q_init, eval_res_jac)

    def _refine_lm_angular(
        self,
        q_init: np.ndarray,
        tau: np.ndarray,
        u_time: np.ndarray,
        g_vec: np.ndarray,
        origins: np.ndarray,
        dirs: np.ndarray,
        u1_basis: np.ndarray,
        u2_basis: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], int]:
        """Levenberg-Marquardt minimizing 2D ray tangent-plane angular error (radians)."""
        n = len(tau)
        grav_term = 0.5 * np.outer(tau ** 2, g_vec)

        def eval_res_jac(q: np.ndarray):
            p0 = q[0:3]
            q1 = q[3:6]
            pts_w = p0 + np.outer(u_time, q1) + grav_term
            w = pts_w - origins
            s = np.einsum("ij,ij->i", dirs, w)
            if np.any(s <= 1e-4):
                return None, None
            a = np.einsum("ij,ij->i", u1_basis, w)
            b = np.einsum("ij,ij->i", u2_basis, w)
            inv_s = 1.0 / s
            inv_s2 = inv_s * inv_s

            res = np.empty(2 * n, dtype=np.float64)
            res[0::2] = a * inv_s
            res[1::2] = b * inv_s

            dr1_dw = (s[:, None] * u1_basis - a[:, None] * dirs) * inv_s2[:, None]
            dr2_dw = (s[:, None] * u2_basis - b[:, None] * dirs) * inv_s2[:, None]

            J = np.empty((2 * n, 6), dtype=np.float64)
            J[0::2, 0:3] = dr1_dw
            J[0::2, 3:6] = dr1_dw * u_time[:, None]
            J[1::2, 0:3] = dr2_dw
            J[1::2, 3:6] = dr2_dw * u_time[:, None]
            return res, J

        return self._run_lm_loop(q_init, eval_res_jac)

    def _run_lm_loop(
        self,
        q_init: np.ndarray,
        eval_res_jac,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], int]:
        """Generic damped Levenberg-Marquardt optimizer in pure NumPy."""
        q = np.asarray(q_init, dtype=np.float64).copy()
        res, J = eval_res_jac(q)
        if res is None or J is None:
            return None, None, None, 0

        cost = 0.5 * float(np.dot(res, res))
        lam = 1e-3
        n_params = len(q)
        iters = 0

        for it in range(1, self.lm_max_iters + 1):
            iters = it
            jtj = J.T @ J
            g_grad = J.T @ res
            if float(np.linalg.norm(g_grad, ord=np.inf)) < 1e-12:
                break

            diag_scale = np.maximum(np.diag(jtj), 1e-8)
            accepted = False

            for _ in range(12):
                A_damp = jtj + lam * np.diag(diag_scale)
                try:
                    step = -np.linalg.solve(A_damp, g_grad)
                except np.linalg.LinAlgError:
                    lam *= 10.0
                    continue

                if not np.all(np.isfinite(step)):
                    lam *= 10.0
                    continue

                q_trial = q + step
                res_trial, J_trial = eval_res_jac(q_trial)
                if res_trial is None or J_trial is None:
                    lam *= 10.0
                    continue

                cost_trial = 0.5 * float(np.dot(res_trial, res_trial))
                if cost_trial <= cost:
                    step_norm = float(np.linalg.norm(step))
                    rel_improv = (cost - cost_trial) / max(cost, 1e-15)
                    q = q_trial
                    res = res_trial
                    J = J_trial
                    cost = cost_trial
                    lam = max(lam * 0.3, 1e-12)
                    accepted = True
                    if step_norm < 1e-11 * (1.0 + float(np.linalg.norm(q))) or rel_improv < 1e-13:
                        return q, res, J, iters
                    break
                else:
                    lam = min(lam * 5.0, 1e12)

            if not accepted:
                break

        return q, res, J, iters

    # ------------------------------------------------------------------
    # Internal Step 6 Gravity Diagnostic Solvers
    # ------------------------------------------------------------------

    def _build_gravity_hints(
        self,
        g_est: float,
        gravity_ref: float,
        within_tolerance: bool,
    ) -> List[str]:
        if within_tolerance:
            return [
                f"Estimated gravity ({g_est:.3f} m/s^2) is consistent with {gravity_ref:.2f} m/s^2."
            ]
        hints = [
            f"Estimated gravity ({g_est:.3f} m/s^2) deviates from {gravity_ref:.2f} m/s^2 by > tolerance."
        ]
        if g_est > gravity_ref:
            hints.append(
                "g_est > g_ref: check if timestamps run too fast (dt underestimated / wrong FPS), "
                "ArUco marker size_m or world coordinates are scaled too large, or extrinsic pitch/height is biased."
            )
        else:
            hints.append(
                "g_est < g_ref: check if timestamps run too slow (dt overestimated), "
                "ArUco marker size_m or world coordinates are scaled too small, "
                "camera extrinsics/reprojection has bias, or aerodynamic drag is significant."
            )
        hints.append(
            "Verify 2D detection sub-pixel bias (motion blur streak offset) and anchor accuracy."
        )
        return hints

    def _diagnose_gravity_height_anchor(
        self,
        ts: np.ndarray,
        origins: np.ndarray,
        dirs: np.ndarray,
        uv: np.ndarray,
        camera_model: Optional[CameraModel],
        anchor_time: float,
        anchor_y: float,
        ground_y: float,
        gravity_ref: float,
        tolerance_pct: float,
    ) -> GravityDiagnosticResult:
        """
        Estimate unknown gravity g anchored by known height Y_w(anchor_time) = anchor_y.
        Re-centering time at s_i = t_i - anchor_time eliminates p_ay = anchor_y exactly,
        yielding 6 unknowns: [p_ax, p_az, v_ax, v_ay, v_az, g].
        """
        n = len(ts)
        # Check non-zero height difference from camera center (otherwise scale invariance remains)
        cam_y_diff = float(np.max(np.abs(origins[:, 1] - anchor_y)))
        if cam_y_diff < 0.05:
            return GravityDiagnosticResult(
                success=False,
                status=FitStatus.SCALE_AMBIGUOUS,
                failure_reason=(
                    f"Camera height (~{float(origins[0, 1]):.3f} m) coincides with anchor_y "
                    f"({anchor_y:.3f} m); height anchor cannot break monocular scale ambiguity."
                ),
                anchor_mode="anchor_height",
                num_valid_observations=n,
                gravity_ref=gravity_ref,
                tolerance_pct=tolerance_pct,
            )

        s_time = ts - anchor_time
        t_scale = max(float(np.max(np.abs(s_time))), 1e-3)
        u_s = s_time / t_scale
        # Unknowns (scaled): phi = [p_ax, p_az, v_ax*T, v_ay*T, v_az*T, g*T^2]
        # P(s) = [0, anchor_y, 0] + [1,0,0]*phi0 + [0,0,1]*phi1
        #        + u_s*[phi2, phi3, phi4] + (-0.5 * u_s^2) * [0, 1, 0] * phi5
        A_lin = np.empty((3 * n, 6), dtype=np.float64)
        b_lin = np.empty(3 * n, dtype=np.float64)
        eye3 = np.eye(3, dtype=np.float64)
        anchor_vec = np.array([0.0, anchor_y, 0.0], dtype=np.float64)

        for i in range(n):
            d = dirs[i]
            P_perp = eye3 - np.outer(d, d)
            M = np.array(
                [
                    [1.0, 0.0, u_s[i], 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, u_s[i], 0.0, -0.5 * (u_s[i] ** 2)],
                    [0.0, 1.0, 0.0, 0.0, u_s[i], 0.0],
                ],
                dtype=np.float64,
            )
            A_lin[3 * i : 3 * i + 3, :] = P_perp @ M
            b_lin[3 * i : 3 * i + 3] = P_perp @ (origins[i] - anchor_vec)

        cond_lin, _ = _svd_solve_and_cov_factor(A_lin)
        if not np.isfinite(cond_lin) or cond_lin > self.max_condition_number:
            return GravityDiagnosticResult(
                success=False,
                status=FitStatus.DEGENERATE_GEOMETRY,
                failure_reason=f"Ill-conditioned gravity diagnostic geometry (cond={cond_lin:.2e}).",
                anchor_mode="anchor_height",
                num_valid_observations=n,
                gravity_ref=gravity_ref,
                tolerance_pct=tolerance_pct,
            )

        phi_init, _, _, _ = np.linalg.lstsq(A_lin, b_lin, rcond=None)
        if not np.all(np.isfinite(phi_init)):
            return GravityDiagnosticResult(
                success=False,
                status=FitStatus.NUMERICAL_INSTABILITY,
                failure_reason="Non-finite initial solution in gravity diagnostic.",
                anchor_mode="anchor_height",
                num_valid_observations=n,
                gravity_ref=gravity_ref,
                tolerance_pct=tolerance_pct,
            )

        use_pixel_space = (
            camera_model is not None
            and np.all(np.isfinite(uv))
            and np.allclose(origins, camera_model.camera_center_world, atol=1e-6)
        )

        # Precompute basis mapping dP_i / dphi (n, 3, 6)
        dP_dphi = np.zeros((n, 3, 6), dtype=np.float64)
        dP_dphi[:, 0, 0] = 1.0
        dP_dphi[:, 2, 1] = 1.0
        dP_dphi[:, 0, 2] = u_s
        dP_dphi[:, 1, 3] = u_s
        dP_dphi[:, 2, 4] = u_s
        dP_dphi[:, 1, 5] = -0.5 * (u_s ** 2)

        if use_pixel_space and camera_model is not None:
            uv_ideal = camera_model.undistort_to_pixels(uv)
            R = camera_model.R
            t_cam = camera_model.t
            fx, fy = camera_model.fx, camera_model.fy
            skew = float(camera_model.camera_matrix[0, 1])
            cx, cy = camera_model.cx, camera_model.cy

            def eval_res_jac(phi: np.ndarray):
                pts_w = anchor_vec + np.einsum("ijk,k->ij", dP_dphi, phi)
                pts_c = (R @ pts_w.T).T + t_cam
                zc = pts_c[:, 2]
                if np.any(zc <= 1e-4):
                    return None, None
                xc, yc = pts_c[:, 0], pts_c[:, 1]
                inv_z = 1.0 / zc
                inv_z2 = inv_z * inv_z
                res = np.empty(2 * n, dtype=np.float64)
                res[0::2] = fx * xc * inv_z + skew * yc * inv_z + cx - uv_ideal[:, 0]
                res[1::2] = fy * yc * inv_z + cy - uv_ideal[:, 1]

                du_dpc = np.stack(
                    [fx * inv_z, np.full(n, skew) * inv_z, -(fx * xc + skew * yc) * inv_z2],
                    axis=1,
                )
                dv_dpc = np.stack([np.zeros(n), fy * inv_z, -(fy * yc) * inv_z2], axis=1)
                du_dpw = du_dpc @ R
                dv_dpw = dv_dpc @ R
                J = np.empty((2 * n, 6), dtype=np.float64)
                J[0::2, :] = np.einsum("ij,ijk->ik", du_dpw, dP_dphi)
                J[1::2, :] = np.einsum("ij,ijk->ik", dv_dpw, dP_dphi)
                return res, J
        else:
            u1_basis, u2_basis = _build_ray_tangent_bases(dirs)

            def eval_res_jac(phi: np.ndarray):
                pts_w = anchor_vec + np.einsum("ijk,k->ij", dP_dphi, phi)
                w = pts_w - origins
                s = np.einsum("ij,ij->i", dirs, w)
                if np.any(s <= 1e-4):
                    return None, None
                a = np.einsum("ij,ij->i", u1_basis, w)
                b = np.einsum("ij,ij->i", u2_basis, w)
                inv_s = 1.0 / s
                inv_s2 = inv_s * inv_s
                res = np.empty(2 * n, dtype=np.float64)
                res[0::2] = a * inv_s
                res[1::2] = b * inv_s
                dr1_dw = (s[:, None] * u1_basis - a[:, None] * dirs) * inv_s2[:, None]
                dr2_dw = (s[:, None] * u2_basis - b[:, None] * dirs) * inv_s2[:, None]
                J = np.empty((2 * n, 6), dtype=np.float64)
                J[0::2, :] = np.einsum("ij,ijk->ik", dr1_dw, dP_dphi)
                J[1::2, :] = np.einsum("ij,ijk->ik", dr2_dw, dP_dphi)
                return res, J

        phi_opt, res_vec, J_opt, _ = self._run_lm_loop(phi_init, eval_res_jac)
        if phi_opt is None or res_vec is None or J_opt is None:
            return GravityDiagnosticResult(
                success=False,
                status=FitStatus.NUMERICAL_INSTABILITY,
                failure_reason="Nonlinear LM refinement failed in height-anchored gravity diagnostic.",
                anchor_mode="anchor_height",
                num_valid_observations=n,
                gravity_ref=gravity_ref,
                tolerance_pct=tolerance_pct,
            )

        p_a = np.array([phi_opt[0], anchor_y, phi_opt[1]], dtype=np.float64)
        v_a = np.array([phi_opt[2], phi_opt[3], phi_opt[4]], dtype=np.float64) / t_scale
        g_est = float(phi_opt[5] / (t_scale ** 2))

        # Shift p0, v0 to t_ref = ts[0]
        t_ref = float(ts[0])
        dt0 = t_ref - anchor_time
        g_vec_est = np.array([0.0, -g_est, 0.0], dtype=np.float64)
        p0_ref = p_a + v_a * dt0 + 0.5 * g_vec_est * (dt0 ** 2)
        v0_ref = v_a + g_vec_est * dt0

        # Covariance of g_est
        _, inv_jtj = _svd_solve_and_cov_factor(J_opt)
        dof = max(1, 2 * n - 6)
        sigma2 = float(np.dot(res_vec, res_vec)) / float(dof)
        g_var = max(0.0, sigma2 * float(inv_jtj[5, 5])) / (t_scale ** 4)
        g_std = float(np.sqrt(g_var)) if np.isfinite(g_var) else None

        pts_opt = anchor_vec + np.einsum("ijk,k->ij", dP_dphi, phi_opt)
        reproj_rmse_px, angular_rmse_rad = self._compute_residual_summaries(
            pts_opt, origins, dirs, uv, camera_model
        )

        # Compute landing point under fitted g_est
        landing_pt, landing_t = self._solve_ground_impact(p0_ref, v0_ref, t_ref, g_est, ground_y)

        rel_err_pct = abs(g_est - gravity_ref) / gravity_ref * 100.0
        within_tol = bool(g_est > 0.0 and rel_err_pct <= tolerance_pct)
        hints = self._build_gravity_hints(g_est, gravity_ref, within_tol)

        return GravityDiagnosticResult(
            success=True,
            status=FitStatus.SUCCESS,
            anchor_mode="anchor_height",
            gravity_est=g_est,
            gravity_std=g_std,
            gravity_ref=gravity_ref,
            relative_error_pct=float(rel_err_pct),
            within_tolerance=within_tol,
            tolerance_pct=tolerance_pct,
            t_ref=t_ref,
            p0_world=p0_ref,
            v0_world=v0_ref,
            landing_point=landing_pt,
            landing_time=landing_t,
            num_valid_observations=n,
            reproj_rmse_px=reproj_rmse_px,
            angular_rmse_rad=angular_rmse_rad,
            diagnostic_hints=hints,
        )

    def _diagnose_gravity_landing_anchor(
        self,
        rays: Sequence[ObservationRay],
        ts: np.ndarray,
        origins: np.ndarray,
        dirs: np.ndarray,
        uv: np.ndarray,
        camera_model: Optional[CameraModel],
        known_landing_xz: Tuple[float, float],
        ground_y: float,
        gravity_ref: float,
        tolerance_pct: float,
    ) -> GravityDiagnosticResult:
        """
        Estimate unknown gravity g anchored by known ground landing point (X_gt, ground_y, Z_gt),
        without requiring prior knowledge of exact impact timestamp t_land.
        """
        n = len(ts)
        # First fit with nominal gravity_ref to obtain scale-free ray shape
        base_fit = self.fit_from_rays(
            rays=rays,
            camera_model=camera_model,
            gravity=gravity_ref,
            ground_y=ground_y,
        )
        if not base_fit.success or base_fit.p0_world is None or base_fit.v0_world is None or base_fit.landing_point is None:
            return GravityDiagnosticResult(
                success=False,
                status=base_fit.status,
                failure_reason=f"Baseline fit failed before landing-anchored gravity diagnostic: {base_fit.failure_reason}",
                anchor_mode="known_landing_xz",
                num_valid_observations=n,
                gravity_ref=gravity_ref,
                tolerance_pct=tolerance_pct,
            )

        # Estimate initial scale factor lambda_0 from C_w -> landing point vector
        cw = origins[0]
        p_gt = np.array([known_landing_xz[0], ground_y, known_landing_xz[1]], dtype=np.float64)
        vec_gt = p_gt - cw
        vec_base = base_fit.landing_point - cw
        denom = float(np.dot(vec_base, vec_base))
        if denom < 1e-9:
            return GravityDiagnosticResult(
                success=False,
                status=FitStatus.DEGENERATE_GEOMETRY,
                failure_reason="Baseline landing point coincides with camera optical center.",
                anchor_mode="known_landing_xz",
                num_valid_observations=n,
                gravity_ref=gravity_ref,
                tolerance_pct=tolerance_pct,
            )

        lam0 = float(np.dot(vec_gt, vec_base) / denom)
        if lam0 <= 0.05 or lam0 > 20.0:
            return GravityDiagnosticResult(
                success=False,
                status=FitStatus.DEGENERATE_GEOMETRY,
                failure_reason=f"Unphysical scale ratio ({lam0:.3f}) between baseline landing and known_landing_xz.",
                anchor_mode="known_landing_xz",
                num_valid_observations=n,
                gravity_ref=gravity_ref,
                tolerance_pct=tolerance_pct,
            )

        t_ref = float(ts[0])
        tau = ts - t_ref
        t_scale = max(float(tau[-1]), 1e-3)
        u_time = tau / t_scale

        p0_init = cw + lam0 * (base_fit.p0_world - cw)
        v0_init = lam0 * base_fit.v0_world
        g_init = lam0 * gravity_ref
        psi_init = np.concatenate([p0_init, v0_init * t_scale, [g_init * (t_scale ** 2)]])

        use_pixel_space = (
            camera_model is not None
            and np.all(np.isfinite(uv))
            and np.allclose(origins, camera_model.camera_center_world, atol=1e-6)
        )
        # Weight for ground-anchor residual so landing constraint is strongly enforced (mm-level)
        land_weight = 1e3 if use_pixel_space else 10.0

        if use_pixel_space and camera_model is not None:
            uv_ideal = camera_model.undistort_to_pixels(uv)
            R = camera_model.R
            t_cam = camera_model.t
            fx, fy = camera_model.fx, camera_model.fy
            skew = float(camera_model.camera_matrix[0, 1])
            cx, cy = camera_model.cx, camera_model.cy
        else:
            u1_basis, u2_basis = _build_ray_tangent_bases(dirs)

        def eval_res_jac(psi: np.ndarray):
            p0 = psi[0:3]
            v0 = psi[3:6] / t_scale
            g_val = float(psi[6] / (t_scale ** 2))
            if g_val <= 0.1:
                return None, None
            g_vec = np.array([0.0, -g_val, 0.0], dtype=np.float64)
            pts_w = p0 + np.outer(tau, v0) + 0.5 * np.outer(tau ** 2, g_vec)

            # Ground impact constraint
            disc = v0[1] * v0[1] + 2.0 * g_val * (p0[1] - ground_y)
            if disc <= 1e-6:
                return None, None
            sqrt_d = float(np.sqrt(disc))
            tau_l = (v0[1] + sqrt_d) / g_val
            if tau_l <= 0.0:
                return None, None
            x_l = p0[0] + v0[0] * tau_l
            z_l = p0[2] + v0[2] * tau_l

            res = np.empty(2 * n + 2, dtype=np.float64)
            J = np.zeros((2 * n + 2, 7), dtype=np.float64)

            if use_pixel_space and camera_model is not None:
                pts_c = (R @ pts_w.T).T + t_cam
                zc = pts_c[:, 2]
                if np.any(zc <= 1e-4):
                    return None, None
                xc, yc = pts_c[:, 0], pts_c[:, 1]
                inv_z = 1.0 / zc
                inv_z2 = inv_z * inv_z
                res[0 : 2 * n : 2] = fx * xc * inv_z + skew * yc * inv_z + cx - uv_ideal[:, 0]
                res[1 : 2 * n : 2] = fy * yc * inv_z + cy - uv_ideal[:, 1]

                du_dpc = np.stack(
                    [fx * inv_z, np.full(n, skew) * inv_z, -(fx * xc + skew * yc) * inv_z2],
                    axis=1,
                )
                dv_dpc = np.stack([np.zeros(n), fy * inv_z, -(fy * yc) * inv_z2], axis=1)
                du_dpw = du_dpc @ R
                dv_dpw = dv_dpc @ R
                J[0 : 2 * n : 2, 0:3] = du_dpw
                J[0 : 2 * n : 2, 3:6] = du_dpw * u_time[:, None]
                J[0 : 2 * n : 2, 6] = du_dpw[:, 1] * (-0.5 * (u_time ** 2))
                J[1 : 2 * n : 2, 0:3] = dv_dpw
                J[1 : 2 * n : 2, 3:6] = dv_dpw * u_time[:, None]
                J[1 : 2 * n : 2, 6] = dv_dpw[:, 1] * (-0.5 * (u_time ** 2))
            else:
                w = pts_w - origins
                s = np.einsum("ij,ij->i", dirs, w)
                if np.any(s <= 1e-4):
                    return None, None
                a = np.einsum("ij,ij->i", u1_basis, w)
                b = np.einsum("ij,ij->i", u2_basis, w)
                inv_s = 1.0 / s
                inv_s2 = inv_s * inv_s
                res[0 : 2 * n : 2] = a * inv_s
                res[1 : 2 * n : 2] = b * inv_s
                dr1_dw = (s[:, None] * u1_basis - a[:, None] * dirs) * inv_s2[:, None]
                dr2_dw = (s[:, None] * u2_basis - b[:, None] * dirs) * inv_s2[:, None]
                J[0 : 2 * n : 2, 0:3] = dr1_dw
                J[0 : 2 * n : 2, 3:6] = dr1_dw * u_time[:, None]
                J[0 : 2 * n : 2, 6] = dr1_dw[:, 1] * (-0.5 * (u_time ** 2))
                J[1 : 2 * n : 2, 0:3] = dr2_dw
                J[1 : 2 * n : 2, 3:6] = dr2_dw * u_time[:, None]
                J[1 : 2 * n : 2, 6] = dr2_dw[:, 1] * (-0.5 * (u_time ** 2))

            # Anchor residuals & exact derivatives w.r.t. scaled psi
            res[2 * n] = land_weight * (x_l - known_landing_xz[0])
            res[2 * n + 1] = land_weight * (z_l - known_landing_xz[1])

            # d(tau_l)/d(p0y, v0y, g) via implicit differentiation of p0y + v0y*tau_l - 0.5*g*tau_l^2 = ground_y
            dtau_dp0y = 1.0 / sqrt_d
            dtau_dv0y = tau_l / sqrt_d
            dtau_dg = -0.5 * (tau_l ** 2) / sqrt_d

            # Chain rule to scaled psi = [p0, v0*T, g*T^2]
            J[2 * n, 0] = land_weight * 1.0
            J[2 * n, 1] = land_weight * v0[0] * dtau_dp0y
            J[2 * n, 3] = land_weight * (tau_l / t_scale)
            J[2 * n, 4] = land_weight * v0[0] * (dtau_dv0y / t_scale)
            J[2 * n, 6] = land_weight * v0[0] * (dtau_dg / (t_scale ** 2))

            J[2 * n + 1, 1] = land_weight * v0[2] * dtau_dp0y
            J[2 * n + 1, 2] = land_weight * 1.0
            J[2 * n + 1, 4] = land_weight * v0[2] * (dtau_dv0y / t_scale)
            J[2 * n + 1, 5] = land_weight * (tau_l / t_scale)
            J[2 * n + 1, 6] = land_weight * v0[2] * (dtau_dg / (t_scale ** 2))

            return res, J

        psi_opt, res_vec, J_opt, _ = self._run_lm_loop(psi_init, eval_res_jac)
        if psi_opt is None or res_vec is None or J_opt is None:
            return GravityDiagnosticResult(
                success=False,
                status=FitStatus.NUMERICAL_INSTABILITY,
                failure_reason="Nonlinear LM refinement failed in landing-anchored gravity diagnostic.",
                anchor_mode="known_landing_xz",
                num_valid_observations=n,
                gravity_ref=gravity_ref,
                tolerance_pct=tolerance_pct,
            )

        p0_opt = psi_opt[0:3].copy()
        v0_opt = (psi_opt[3:6] / t_scale).copy()
        g_est = float(psi_opt[6] / (t_scale ** 2))

        _, inv_jtj = _svd_solve_and_cov_factor(J_opt)
        dof = max(1, 2 * n + 2 - 7)
        obs_res = res_vec[: 2 * n]
        sigma2 = float(np.dot(obs_res, obs_res)) / float(max(1, 2 * n - 6))
        g_var = max(0.0, sigma2 * float(inv_jtj[6, 6])) / (t_scale ** 4)
        g_std = float(np.sqrt(g_var)) if np.isfinite(g_var) else None

        pts_opt = (
            p0_opt
            + np.outer(tau, v0_opt)
            + 0.5 * np.outer(tau ** 2, np.array([0.0, -g_est, 0.0]))
        )
        reproj_rmse_px, angular_rmse_rad = self._compute_residual_summaries(
            pts_opt, origins, dirs, uv, camera_model
        )
        landing_pt, landing_t = self._solve_ground_impact(p0_opt, v0_opt, t_ref, g_est, ground_y)

        rel_err_pct = abs(g_est - gravity_ref) / gravity_ref * 100.0
        within_tol = bool(g_est > 0.0 and rel_err_pct <= tolerance_pct)
        hints = self._build_gravity_hints(g_est, gravity_ref, within_tol)

        return GravityDiagnosticResult(
            success=True,
            status=FitStatus.SUCCESS,
            anchor_mode="known_landing_xz",
            gravity_est=g_est,
            gravity_std=g_std,
            gravity_ref=gravity_ref,
            relative_error_pct=float(rel_err_pct),
            within_tolerance=within_tol,
            tolerance_pct=tolerance_pct,
            t_ref=t_ref,
            p0_world=p0_opt,
            v0_world=v0_opt,
            landing_point=landing_pt,
            landing_time=landing_t,
            num_valid_observations=n,
            reproj_rmse_px=reproj_rmse_px,
            angular_rmse_rad=angular_rmse_rad,
            diagnostic_hints=hints,
        )

    def _diagnose_gravity_multicamera(
        self,
        ts: np.ndarray,
        origins: np.ndarray,
        dirs: np.ndarray,
        uv: np.ndarray,
        camera_model: Optional[CameraModel],
        ground_y: float,
        gravity_ref: float,
        tolerance_pct: float,
    ) -> GravityDiagnosticResult:
        """Estimate 7-DOF [p0, v0, g] directly when rays originate from multiple camera centers."""
        n = len(ts)
        t_ref = float(ts[0])
        tau = ts - t_ref
        t_scale = max(float(tau[-1]), 1e-3)
        u_time = tau / t_scale

        A_lin = np.empty((3 * n, 7), dtype=np.float64)
        b_lin = np.empty(3 * n, dtype=np.float64)
        eye3 = np.eye(3, dtype=np.float64)
        e_neg_y = np.array([0.0, -1.0, 0.0], dtype=np.float64)

        for i in range(n):
            d = dirs[i]
            P_perp = eye3 - np.outer(d, d)
            A_lin[3 * i : 3 * i + 3, 0:3] = P_perp
            A_lin[3 * i : 3 * i + 3, 3:6] = u_time[i] * P_perp
            A_lin[3 * i : 3 * i + 3, 6] = 0.5 * (u_time[i] ** 2) * (P_perp @ e_neg_y)
            b_lin[3 * i : 3 * i + 3] = P_perp @ origins[i]

        cond_lin, _ = _svd_solve_and_cov_factor(A_lin)
        if not np.isfinite(cond_lin) or cond_lin > self.max_condition_number:
            return GravityDiagnosticResult(
                success=False,
                status=FitStatus.DEGENERATE_GEOMETRY,
                failure_reason=f"Ill-conditioned multi-camera gravity geometry (cond={cond_lin:.2e}).",
                anchor_mode="multi_camera",
                num_valid_observations=n,
                gravity_ref=gravity_ref,
                tolerance_pct=tolerance_pct,
            )

        psi_init, _, _, _ = np.linalg.lstsq(A_lin, b_lin, rcond=None)
        u1_basis, u2_basis = _build_ray_tangent_bases(dirs)

        def eval_res_jac(psi: np.ndarray):
            p0 = psi[0:3]
            q1 = psi[3:6]
            g_scaled = float(psi[6])
            pts_w = (
                p0
                + np.outer(u_time, q1)
                + 0.5 * np.outer(u_time ** 2, np.array([0.0, -g_scaled, 0.0]))
            )
            w = pts_w - origins
            s = np.einsum("ij,ij->i", dirs, w)
            if np.any(s <= 1e-4):
                return None, None
            a = np.einsum("ij,ij->i", u1_basis, w)
            b = np.einsum("ij,ij->i", u2_basis, w)
            inv_s = 1.0 / s
            inv_s2 = inv_s * inv_s
            res = np.empty(2 * n, dtype=np.float64)
            res[0::2] = a * inv_s
            res[1::2] = b * inv_s
            dr1_dw = (s[:, None] * u1_basis - a[:, None] * dirs) * inv_s2[:, None]
            dr2_dw = (s[:, None] * u2_basis - b[:, None] * dirs) * inv_s2[:, None]
            J = np.empty((2 * n, 7), dtype=np.float64)
            J[0::2, 0:3] = dr1_dw
            J[0::2, 3:6] = dr1_dw * u_time[:, None]
            J[0::2, 6] = dr1_dw[:, 1] * (-0.5 * (u_time ** 2))
            J[1::2, 0:3] = dr2_dw
            J[1::2, 3:6] = dr2_dw * u_time[:, None]
            J[1::2, 6] = dr2_dw[:, 1] * (-0.5 * (u_time ** 2))
            return res, J

        psi_opt, res_vec, J_opt, _ = self._run_lm_loop(psi_init, eval_res_jac)
        if psi_opt is None or res_vec is None or J_opt is None:
            return GravityDiagnosticResult(
                success=False,
                status=FitStatus.NUMERICAL_INSTABILITY,
                failure_reason="Nonlinear LM refinement failed in multi-camera gravity diagnostic.",
                anchor_mode="multi_camera",
                num_valid_observations=n,
                gravity_ref=gravity_ref,
                tolerance_pct=tolerance_pct,
            )

        p0_opt = psi_opt[0:3].copy()
        v0_opt = (psi_opt[3:6] / t_scale).copy()
        g_est = float(psi_opt[6] / (t_scale ** 2))

        _, inv_jtj = _svd_solve_and_cov_factor(J_opt)
        dof = max(1, 2 * n - 7)
        sigma2 = float(np.dot(res_vec, res_vec)) / float(dof)
        g_var = max(0.0, sigma2 * float(inv_jtj[6, 6])) / (t_scale ** 4)
        g_std = float(np.sqrt(g_var)) if np.isfinite(g_var) else None

        pts_opt = (
            p0_opt
            + np.outer(tau, v0_opt)
            + 0.5 * np.outer(tau ** 2, np.array([0.0, -g_est, 0.0]))
        )
        reproj_rmse_px, angular_rmse_rad = self._compute_residual_summaries(
            pts_opt, origins, dirs, uv, None
        )
        landing_pt, landing_t = self._solve_ground_impact(p0_opt, v0_opt, t_ref, g_est, ground_y)

        rel_err_pct = abs(g_est - gravity_ref) / gravity_ref * 100.0
        within_tol = bool(g_est > 0.0 and rel_err_pct <= tolerance_pct)
        hints = self._build_gravity_hints(g_est, gravity_ref, within_tol)

        return GravityDiagnosticResult(
            success=True,
            status=FitStatus.SUCCESS,
            anchor_mode="multi_camera",
            gravity_est=g_est,
            gravity_std=g_std,
            gravity_ref=gravity_ref,
            relative_error_pct=float(rel_err_pct),
            within_tolerance=within_tol,
            tolerance_pct=tolerance_pct,
            t_ref=t_ref,
            p0_world=p0_opt,
            v0_world=v0_opt,
            landing_point=landing_pt,
            landing_time=landing_t,
            num_valid_observations=n,
            reproj_rmse_px=reproj_rmse_px,
            angular_rmse_rad=angular_rmse_rad,
            diagnostic_hints=hints,
        )

    @staticmethod
    def _compute_residual_summaries(
        pts_opt: np.ndarray,
        origins: np.ndarray,
        dirs: np.ndarray,
        uv: np.ndarray,
        camera_model: Optional[CameraModel],
    ) -> Tuple[Optional[float], float]:
        rel_w = pts_opt - origins
        depths = np.einsum("ij,ij->i", rel_w, dirs)
        perp_vecs = rel_w - depths[:, None] * dirs
        perp_dists = np.linalg.norm(perp_vecs, axis=1)
        angular_rmse_rad = float(
            np.sqrt(np.mean(np.arctan2(perp_dists, np.maximum(depths, 1e-12)) ** 2))
        )
        reproj_rmse_px: Optional[float] = None
        if camera_model is not None and np.all(np.isfinite(uv)):
            proj_uv = camera_model.project_points(pts_opt)
            pix_errs = np.linalg.norm(proj_uv - uv, axis=1)
            reproj_rmse_px = float(np.sqrt(np.mean(pix_errs ** 2)))
        return reproj_rmse_px, angular_rmse_rad

    @staticmethod
    def _solve_ground_impact(
        p0: np.ndarray,
        v0: np.ndarray,
        t_ref: float,
        g_val: float,
        ground_y: float,
    ) -> Tuple[Optional[np.ndarray], Optional[float]]:
        if g_val <= 0.0:
            return None, None
        disc = float(v0[1] ** 2 + 2.0 * g_val * (p0[1] - ground_y))
        if disc <= 0.0:
            return None, None
        tau_l = (float(v0[1]) + float(np.sqrt(disc))) / g_val
        if tau_l <= 0.0:
            return None, None
        landing_pt = np.array(
            [float(p0[0] + v0[0] * tau_l), ground_y, float(p0[2] + v0[2] * tau_l)],
            dtype=np.float64,
        )
        return landing_pt, t_ref + tau_l
