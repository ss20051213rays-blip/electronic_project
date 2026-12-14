"""
Extension D: 3D court geometry & back-projection ray consistency filter.

Lifts 2D candidate observations to world viewing rays r(s) = C_w + s * d_w
(never assuming single-frame depth), and filters false positives (court lines,
white shoes, stands, sky glints) using:
  1. Ray-AABB court bounding-volume intersection (Slab Method with |d_i| < 1e-6
     parallel-ray zero-division protection).
  2. Ground-plane intersection forwardness sanity check.
  3. 3D point-to-ray perpendicular distance gate D_perp <= max(0.20 m, 3*sigma_3d)
     with forward projection check s_proj > 0 against EKF predicted 3D ball.
  4. Calibration pre-condition gate (G2-b): cleanly degrades if intrinsic RMS >= 0.5 px
     or extrinsic reprojection error > 2.0 px.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    from src.camera_geometry import CameraModel, _undistort_points_high_precision
except ImportError:
    from camera_geometry import CameraModel, _undistort_points_high_precision


@dataclass(frozen=True)
class CourtBounds:
    """3D Axis-Aligned Bounding Box (meters) enclosing valid tennis ball flight space."""

    x_min: float = -6.0
    x_max: float = 6.0
    y_min: float = 0.0
    y_max: float = 8.0
    z_min: float = -15.0
    z_max: float = 15.0

    def as_array(self) -> np.ndarray:
        """Return bounds packed as [x_min, x_max, y_min, y_max, z_min, z_max]."""
        return np.array(
            [self.x_min, self.x_max, self.y_min, self.y_max, self.z_min, self.z_max],
            dtype=np.float64,
        )


@dataclass
class GeometryValidationResult:
    """Structured output of CourtGeometryFilter.validate_candidate()."""

    valid: bool
    reason: str
    degraded: bool = False
    d_w: Optional[np.ndarray] = None
    s_enter: Optional[float] = None
    s_exit: Optional[float] = None
    s_ground: Optional[float] = None
    d_perp: Optional[float] = None
    s_proj: Optional[float] = None


class CourtGeometryFilter:
    """
    Monocular 3D ray-space geometry filter for rejecting false-positive 2D detections.
    """

    def __init__(
        self,
        K: np.ndarray,
        dist: Optional[np.ndarray],
        R: np.ndarray,
        tvec: np.ndarray,
        bounds: Optional[CourtBounds] = None,
        max_ray_dist_m: float = 0.20,
        calibration_valid: bool = True,
        intrinsic_rms_px: Optional[float] = None,
        extrinsic_reproj_px: Optional[float] = None,
        max_intrinsic_rms_px: float = 0.5,
        max_extrinsic_reproj_px: float = 2.0,
        eps: float = 1e-6,
    ) -> None:
        self.K = np.asarray(K, dtype=np.float64).reshape(3, 3)
        self.dist = (
            np.zeros(5, dtype=np.float64)
            if dist is None
            else np.asarray(dist, dtype=np.float64).reshape(-1)
        )
        self.R = np.asarray(R, dtype=np.float64).reshape(3, 3)
        self.tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        self.C_w = (-self.R.T @ self.tvec).reshape(3).astype(np.float64)

        self.bounds = CourtBounds() if bounds is None else bounds
        self.bounds_array = self.bounds.as_array()
        self.max_ray_dist_m = float(max_ray_dist_m)
        self.calibration_valid = bool(calibration_valid)
        self.intrinsic_rms_px = None if intrinsic_rms_px is None else float(intrinsic_rms_px)
        self.extrinsic_reproj_px = None if extrinsic_reproj_px is None else float(extrinsic_reproj_px)
        self.max_intrinsic_rms_px = float(max_intrinsic_rms_px)
        self.max_extrinsic_reproj_px = float(max_extrinsic_reproj_px)
        self.eps = float(eps)

    @classmethod
    def from_camera_model(
        cls,
        camera_model: CameraModel,
        **kwargs,
    ) -> "CourtGeometryFilter":
        """Construct filter directly from a calibrated CameraModel."""
        return cls(
            K=camera_model.camera_matrix,
            dist=camera_model.dist_coeffs,
            R=camera_model.R,
            tvec=camera_model.tvec,
            **kwargs,
        )

    @property
    def is_active(self) -> bool:
        """G2-b calibration quality gate: deactivate geometric filtering when uncalibrated."""
        if not self.calibration_valid:
            return False
        if self.intrinsic_rms_px is not None and self.intrinsic_rms_px >= self.max_intrinsic_rms_px:
            return False
        if self.extrinsic_reproj_px is not None and self.extrinsic_reproj_px > self.max_extrinsic_reproj_px:
            return False
        return True

    def lift_ray(self, u_px: float, v_px: float) -> np.ndarray:
        """Undistort 2D pixel coordinate and back-project to unit world direction d_w."""
        pt = np.array([[float(u_px), float(v_px)]], dtype=np.float64)
        norm_xy = _undistort_points_high_precision(pt, self.K, self.dist)[0]
        d_c = np.array([norm_xy[0], norm_xy[1], 1.0], dtype=np.float64)
        d_w = self.R.T @ d_c
        d_norm = float(np.linalg.norm(d_w))
        if d_norm < 1e-12:
            raise ValueError("Degenerate viewing ray direction with zero norm.")
        return (d_w / d_norm).astype(np.float64)

    def intersect_aabb(
        self,
        d_w: np.ndarray,
        origin_world: Optional[np.ndarray] = None,
        eps: Optional[float] = None,
    ) -> Tuple[bool, float, float]:
        """
        Slab Method forward ray-AABB intersection (s >= 0) with parallel-ray
        zero-division protection (|d_{w,i}| < eps).
        """
        origin = self.C_w if origin_world is None else np.asarray(origin_world, dtype=np.float64).reshape(3)
        d_arr = np.asarray(d_w, dtype=np.float64).reshape(3)
        tol = self.eps if eps is None else float(eps)

        s_min = -float("inf")
        s_max = float("inf")
        for i in range(3):
            b_min = float(self.bounds_array[2 * i])
            b_max = float(self.bounds_array[2 * i + 1])
            c_i = float(origin[i])
            d_i = float(d_arr[i])
            if abs(d_i) >= tol:
                s1 = (b_min - c_i) / d_i
                s2 = (b_max - c_i) / d_i
                s_min = max(s_min, min(s1, s2))
                s_max = min(s_max, max(s1, s2))
            else:
                if c_i < b_min or c_i > b_max:
                    return False, -1.0, -1.0

        if s_max < max(0.0, s_min):
            return False, -1.0, -1.0
        return True, float(max(0.0, s_min)), float(s_max)

    def ground_intersection(
        self,
        d_w: np.ndarray,
        ground_y: float = 0.0,
        origin_world: Optional[np.ndarray] = None,
    ) -> Tuple[bool, Optional[float], Optional[np.ndarray]]:
        """
        Intersect viewing ray with horizontal ground plane Y_w = ground_y.
        Returns (forward_hit, s_ground, ground_point).
        """
        origin = self.C_w if origin_world is None else np.asarray(origin_world, dtype=np.float64).reshape(3)
        d_arr = np.asarray(d_w, dtype=np.float64).reshape(3)
        if abs(float(d_arr[1])) < self.eps:
            return False, None, None
        s_ground = (float(ground_y) - float(origin[1])) / float(d_arr[1])
        if s_ground <= 0.0:
            return False, float(s_ground), None
        point = origin + s_ground * d_arr
        return True, float(s_ground), point.astype(np.float64)

    def point_to_ray_distance(
        self,
        P_3d: np.ndarray,
        d_w: np.ndarray,
        origin_world: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        """
        Compute Euclidean perpendicular distance D_perp between predicted 3D ball
        position P_3d and forward ray r(s) = origin + s * d_w, plus scalar projection s_proj.
        """
        origin = self.C_w if origin_world is None else np.asarray(origin_world, dtype=np.float64).reshape(3)
        p_arr = np.asarray(P_3d, dtype=np.float64).reshape(3)
        d_arr = np.asarray(d_w, dtype=np.float64).reshape(3)
        d_unit = d_arr / float(np.linalg.norm(d_arr))

        delta_p = p_arr - origin
        s_proj = float(np.dot(delta_p, d_unit))
        if s_proj <= 0.0:
            return float(np.linalg.norm(delta_p)), s_proj
        perp_vec = delta_p - s_proj * d_unit
        return float(np.linalg.norm(perp_vec)), s_proj

    def validate_candidate(
        self,
        u_px: float,
        v_px: float,
        P_pred_3d: Optional[np.ndarray] = None,
        sigma_3d: float = 0.0,
    ) -> GeometryValidationResult:
        """
        Run full 3D court AABB + ground forwardness + point-to-ray distance validation.
        Respects calibration gate (G2-b).
        """
        if not self.is_active:
            return GeometryValidationResult(
                valid=True,
                reason="Calibration gate inactive: degraded to E1+E3 mode",
                degraded=True,
            )

        d_w = self.lift_ray(u_px, v_px)
        hit, s_enter, s_exit = self.intersect_aabb(d_w)
        if not hit:
            return GeometryValidationResult(
                valid=False,
                reason="Ray misses court 3D AABB",
                d_w=d_w,
                s_enter=s_enter,
                s_exit=s_exit,
            )

        g_ok, s_ground, _ = self.ground_intersection(d_w, ground_y=self.bounds.y_min)
        if P_pred_3d is not None and float(P_pred_3d[1]) < float(self.C_w[1]) - 0.5 and not g_ok:
            return GeometryValidationResult(
                valid=False,
                reason="Ground ray direction backwards for low target",
                d_w=d_w,
                s_enter=s_enter,
                s_exit=s_exit,
                s_ground=s_ground,
            )

        d_perp: Optional[float] = None
        s_proj: Optional[float] = None
        if P_pred_3d is not None:
            d_perp, s_proj = self.point_to_ray_distance(P_pred_3d, d_w)
            max_dist = max(self.max_ray_dist_m, 3.0 * max(0.0, float(sigma_3d)))
            if s_proj <= 0.0:
                return GeometryValidationResult(
                    valid=False,
                    reason="Predicted target behind camera along ray",
                    d_w=d_w,
                    s_enter=s_enter,
                    s_exit=s_exit,
                    s_ground=s_ground,
                    d_perp=d_perp,
                    s_proj=s_proj,
                )
            if d_perp > max_dist:
                return GeometryValidationResult(
                    valid=False,
                    reason=f"Ray perpendicular distance excessive: {d_perp:.3f}m > {max_dist:.3f}m",
                    d_w=d_w,
                    s_enter=s_enter,
                    s_exit=s_exit,
                    s_ground=s_ground,
                    d_perp=d_perp,
                    s_proj=s_proj,
                )

        return GeometryValidationResult(
            valid=True,
            reason="Valid",
            degraded=False,
            d_w=d_w,
            s_enter=s_enter,
            s_exit=s_exit,
            s_ground=s_ground,
            d_perp=d_perp,
            s_proj=s_proj,
        )

    def filter_candidates(
        self,
        candidates: Sequence[Tuple[float, float]],
        P_pred_3d: Optional[np.ndarray] = None,
        sigma_3d: float = 0.0,
    ) -> List[Tuple[int, GeometryValidationResult]]:
        """Validate multiple (u, v) candidates and return accepted (index, result) pairs."""
        accepted: List[Tuple[int, GeometryValidationResult]] = []
        for idx, (u_px, v_px) in enumerate(candidates):
            res = self.validate_candidate(u_px, v_px, P_pred_3d=P_pred_3d, sigma_3d=sigma_3d)
            if res.valid:
                accepted.append((idx, res))
        accepted.sort(key=lambda item: float("inf") if item[1].d_perp is None else item[1].d_perp)
        return accepted
