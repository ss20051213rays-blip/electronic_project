"""
Camera geometry, projection, undistortion, and 3D viewing-ray utilities (Stage 4).

World coordinate system convention (aligned with Stage 1 CalibrationManager):
- Ground plane: Y_w = 0
- Vertical up axis: +Y_w (gravity acts along -Y_w: g_vec = [0, -g, 0])
- Horizontal court plane: (X_w, Z_w)
- Camera projection: p_c = R @ p_w + t, with optical center C_w = -R.T @ t
- Camera frame (OpenCV pinhole standard): +X_c right, +Y_c down, +Z_c forward.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class ObservationRay:
    """Single 2D observation converted into a 3D world-frame viewing ray."""

    t: float
    origin_world: np.ndarray  # shape (3,), camera optical center C_w
    direction_world: np.ndarray  # shape (3,), unit vector ||d_w|| == 1
    u: float
    v: float
    normalized_xy: Optional[np.ndarray] = None  # shape (2,), undistorted (x_n, y_n)
    frame: Optional[int] = None
    conf: Optional[float] = None


def _undistort_points_high_precision(
    pixels_uv: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
) -> np.ndarray:
    """
    Undistort pixel coordinates to normalized camera coordinates (x_n, y_n)
    with machine-precision iterative inversion across OpenCV 4.x and 5.0.
    """
    pts = np.asarray(pixels_uv, dtype=np.float64).reshape(-1, 1, 2)
    K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    D = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 1e-12)

    if D.size == 0 or np.allclose(D, 0.0):
        # Exact analytical inversion when distortion is zero
        uv = pts.reshape(-1, 2)
        fx, fy = K[0, 0], K[1, 1]
        cx, cy = K[0, 2], K[1, 2]
        skew = K[0, 1]
        yn = (uv[:, 1] - cy) / fy
        xn = (uv[:, 0] - cx - skew * yn) / fx
        return np.stack([xn, yn], axis=1)

    try:
        # OpenCV 5.0+ supports criteria directly on cv2.undistortPoints
        undist = cv2.undistortPoints(pts, K, D, criteria=criteria)
        return undist.reshape(-1, 2).astype(np.float64)
    except TypeError:
        pass

    if hasattr(cv2, "undistortPointsIter"):
        undist = cv2.undistortPointsIter(pts, K, D, None, None, criteria)
        return undist.reshape(-1, 2).astype(np.float64)

    undist = cv2.undistortPoints(pts, K, D)
    return undist.reshape(-1, 2).astype(np.float64)


class CameraModel:
    """
    Calibrated pinhole + lens-distortion camera model supporting:
    - Exact 3D->2D projection via cv2.projectPoints (with manual reference verifier)
    - High-precision 2D->3D undistorted world-coordinate viewing ray generation
    - Direct loading from CalibrationManager or synthetic look-at construction.
    """

    def __init__(
        self,
        camera_matrix: np.ndarray,
        dist_coeffs: Optional[np.ndarray],
        rvec: np.ndarray,
        tvec: np.ndarray,
        resolution: Tuple[int, int] = (1920, 1080),
    ) -> None:
        self.camera_matrix = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
        if dist_coeffs is None:
            self.dist_coeffs = np.zeros(5, dtype=np.float64)
        else:
            self.dist_coeffs = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
        self.rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
        self.tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
        self.resolution = (int(resolution[0]), int(resolution[1]))

        R, _ = cv2.Rodrigues(self.rvec)
        self.R = np.asarray(R, dtype=np.float64)
        self.t = self.tvec.reshape(3)
        self.camera_center_world = (-self.R.T @ self.tvec).reshape(3)

        # Validate basic camera matrix sanity
        if self.camera_matrix[0, 0] <= 0.0 or self.camera_matrix[1, 1] <= 0.0:
            raise ValueError("Camera focal lengths fx, fy must be strictly positive.")

    @property
    def width(self) -> int:
        return self.resolution[0]

    @property
    def height(self) -> int:
        return self.resolution[1]

    @property
    def fx(self) -> float:
        return float(self.camera_matrix[0, 0])

    @property
    def fy(self) -> float:
        return float(self.camera_matrix[1, 1])

    @property
    def cx(self) -> float:
        return float(self.camera_matrix[0, 2])

    @property
    def cy(self) -> float:
        return float(self.camera_matrix[1, 2])

    @classmethod
    def from_calibration_manager(cls, manager) -> "CameraModel":
        """Build CameraModel from a Stage 1 CalibrationManager instance."""
        mtx, dist, resolution = manager.load_intrinsics()
        if mtx is None:
            raise ValueError("Intrinsics not found in CalibrationManager.")
        rvec, tvec, _session_id = manager.load_extrinsic()
        if rvec is None or tvec is None:
            raise ValueError("Valid extrinsic parameters not found in CalibrationManager.")
        return cls(
            camera_matrix=mtx,
            dist_coeffs=dist,
            rvec=rvec,
            tvec=tvec,
            resolution=tuple(resolution),
        )

    @classmethod
    def from_look_at(
        cls,
        camera_pos_world: np.ndarray,
        target_world: np.ndarray,
        camera_matrix: np.ndarray,
        dist_coeffs: Optional[np.ndarray] = None,
        resolution: Tuple[int, int] = (1920, 1080),
        world_up: Tuple[float, float, float] = (0.0, 1.0, 0.0),
    ) -> "CameraModel":
        """
        Construct an upright OpenCV camera (image +v points downward, world +Y_w points upward)
        located at camera_pos_world looking toward target_world.
        Guarantees R in SO(3) with det(R) = +1.
        """
        cam_pos = np.asarray(camera_pos_world, dtype=np.float64).reshape(3)
        target = np.asarray(target_world, dtype=np.float64).reshape(3)
        forward = target - cam_pos
        dist_norm = float(np.linalg.norm(forward))
        if dist_norm < 1e-9:
            raise ValueError("camera_pos_world and target_world must not coincide.")
        z_c = forward / dist_norm

        up = np.asarray(world_up, dtype=np.float64).reshape(3)
        up = up / np.linalg.norm(up)

        # If looking nearly straight along +/-world_up, choose fallback horizontal reference
        if abs(float(np.dot(z_c, up))) > 0.9999:
            up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(float(np.dot(z_c, up))) > 0.9999:
                up = np.array([1.0, 0.0, 0.0], dtype=np.float64)

        # In OpenCV camera frame: +X_c right, +Y_c down, +Z_c forward, right-handed (X x Y = Z)
        # x_c = z_c x world_up ensures y_c = z_c x x_c points generally downward (-world_up)
        x_c = np.cross(z_c, up)
        x_c = x_c / np.linalg.norm(x_c)
        y_c = np.cross(z_c, x_c)
        y_c = y_c / np.linalg.norm(y_c)

        R = np.stack([x_c, y_c, z_c], axis=0)
        # Verify right-handedness
        if np.linalg.det(R) < 0.0:
            x_c = -x_c
            R = np.stack([x_c, y_c, z_c], axis=0)

        tvec = (-R @ cam_pos).reshape(3, 1)
        rvec, _ = cv2.Rodrigues(R)
        return cls(
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs,
            rvec=rvec,
            tvec=tvec,
            resolution=resolution,
        )

    def world_to_camera(self, points_world: np.ndarray) -> np.ndarray:
        """Transform world points (N, 3) or (3,) into camera coordinates."""
        pts = np.asarray(points_world, dtype=np.float64)
        single = pts.ndim == 1
        pts_2d = pts.reshape(-1, 3)
        pts_cam = (self.R @ pts_2d.T).T + self.t
        return pts_cam[0] if single else pts_cam

    def project_points(
        self,
        points_world: np.ndarray,
        return_visibility: bool = False,
    ):
        """
        Project 3D world points onto distorted 2D pixels using cv2.projectPoints.
        Returns:
          - pixels: (N, 2) or (2,) if single point input
          - if return_visibility=True: (pixels, in_front_mask, in_bounds_mask)
        """
        pts = np.asarray(points_world, dtype=np.float64)
        single = pts.ndim == 1
        pts_2d = np.ascontiguousarray(pts.reshape(-1, 3), dtype=np.float64)

        pts_cam = self.world_to_camera(pts_2d)
        in_front = pts_cam[:, 2] > 1e-6

        if len(pts_2d) == 0:
            empty_uv = np.zeros((0, 2), dtype=np.float64)
            empty_mask = np.zeros((0,), dtype=bool)
            if return_visibility:
                return empty_uv, empty_mask, empty_mask
            return empty_uv

        proj, _ = cv2.projectPoints(
            pts_2d,
            self.rvec,
            self.tvec,
            self.camera_matrix,
            self.dist_coeffs,
        )
        uv = proj.reshape(-1, 2).astype(np.float64)

        in_bounds = (
            in_front
            & np.isfinite(uv[:, 0])
            & np.isfinite(uv[:, 1])
            & (uv[:, 0] >= 0.0)
            & (uv[:, 0] < float(self.width))
            & (uv[:, 1] >= 0.0)
            & (uv[:, 1] < float(self.height))
        )

        if single:
            if return_visibility:
                return uv[0], bool(in_front[0]), bool(in_bounds[0])
            return uv[0]
        if return_visibility:
            return uv, in_front, in_bounds
        return uv

    def project_points_manual(self, points_world: np.ndarray) -> np.ndarray:
        """
        Explicit analytical pinhole + Brown-Conrady / rational lens distortion projection
        used as an independent mathematical cross-check against cv2.projectPoints.
        Supports 0, 4, 5, or 8 distortion parameters (k1, k2, p1, p2[, k3[, k4, k5, k6]]).
        """
        pts = np.asarray(points_world, dtype=np.float64)
        single = pts.ndim == 1
        pts_2d = pts.reshape(-1, 3)

        pts_cam = self.world_to_camera(pts_2d)
        x = pts_cam[:, 0] / pts_cam[:, 2]
        y = pts_cam[:, 1] / pts_cam[:, 2]

        d = np.zeros(8, dtype=np.float64)
        n_copy = min(len(self.dist_coeffs), 8)
        d[:n_copy] = self.dist_coeffs[:n_copy]
        k1, k2, p1, p2, k3, k4, k5, k6 = d

        r2 = x * x + y * y
        r4 = r2 * r2
        r6 = r4 * r2
        radial = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / (
            1.0 + k4 * r2 + k5 * r4 + k6 * r6
        )

        x_dist = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        y_dist = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y

        u = self.fx * x_dist + self.camera_matrix[0, 1] * y_dist + self.cx
        v = self.fy * y_dist + self.cy
        uv = np.stack([u, v], axis=1)
        return uv[0] if single else uv

    def undistort_pixels(self, pixels_uv: np.ndarray) -> np.ndarray:
        """
        Remove lens distortion and convert observed pixels (u, v) into normalized
        camera coordinates (x_n, y_n) on the Z_c = 1 plane.
        """
        pts = np.asarray(pixels_uv, dtype=np.float64)
        single = pts.ndim == 1
        norm_xy = _undistort_points_high_precision(pts, self.camera_matrix, self.dist_coeffs)
        return norm_xy[0] if single else norm_xy

    def undistort_to_pixels(self, pixels_uv: np.ndarray) -> np.ndarray:
        """
        Remove lens distortion and map back to ideal pinhole pixel coordinates
        using camera intrinsics K: u' = fx * x_n + cx, v' = fy * y_n + cy.
        """
        pts = np.asarray(pixels_uv, dtype=np.float64)
        single = pts.ndim == 1
        norm_xy = self.undistort_pixels(pts.reshape(-1, 2))
        u_ideal = self.fx * norm_xy[:, 0] + self.camera_matrix[0, 1] * norm_xy[:, 1] + self.cx
        v_ideal = self.fy * norm_xy[:, 1] + self.cy
        uv_ideal = np.stack([u_ideal, v_ideal], axis=1)
        return uv_ideal[0] if single else uv_ideal

    def pixels_to_rays(
        self,
        pixels_uv: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Convert observed distorted pixel coordinates (N, 2) into world-frame viewing rays.

        Returns:
            origins_world: (N, 3) camera optical centers C_w
            directions_world: (N, 3) unit ray directions in world coordinates (||d_w|| == 1)
            normalized_xy: (N, 2) undistorted normalized image coordinates (x_n, y_n)
        """
        pts = np.asarray(pixels_uv, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return (
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 3), dtype=np.float64),
                np.zeros((0, 2), dtype=np.float64),
            )

        norm_xy = self.undistort_pixels(pts)
        dirs_cam = np.concatenate(
            [norm_xy, np.ones((len(norm_xy), 1), dtype=np.float64)], axis=1
        )
        dirs_cam = dirs_cam / np.linalg.norm(dirs_cam, axis=1, keepdims=True)
        dirs_world = (self.R.T @ dirs_cam.T).T
        dirs_world = dirs_world / np.linalg.norm(dirs_world, axis=1, keepdims=True)
        origins_world = np.broadcast_to(self.camera_center_world, (len(pts), 3)).copy()
        return origins_world, dirs_world, norm_xy

    def pixel_to_ray(
        self,
        u: float,
        v: float,
        t: float = 0.0,
        frame: Optional[int] = None,
        conf: Optional[float] = None,
    ) -> ObservationRay:
        """Convert a single pixel observation (u, v) at timestamp t into an ObservationRay."""
        origins, dirs, norm_xy = self.pixels_to_rays(np.array([[u, v]], dtype=np.float64))
        return ObservationRay(
            t=float(t),
            origin_world=origins[0],
            direction_world=dirs[0],
            u=float(u),
            v=float(v),
            normalized_xy=norm_xy[0],
            frame=frame,
            conf=conf,
        )

    def observations_to_rays(
        self,
        timestamps: np.ndarray,
        pixels_uv: np.ndarray,
        frames: Optional[np.ndarray] = None,
        confs: Optional[np.ndarray] = None,
    ) -> list[ObservationRay]:
        """Batch-convert parallel arrays of timestamps and pixels into ObservationRay objects."""
        ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        uv = np.asarray(pixels_uv, dtype=np.float64).reshape(-1, 2)
        if len(ts) != len(uv):
            raise ValueError(
                f"Length mismatch: timestamps ({len(ts)}) != pixels_uv ({len(uv)})."
            )
        origins, dirs, norm_xy = self.pixels_to_rays(uv)
        rays: list[ObservationRay] = []
        for i in range(len(ts)):
            rays.append(
                ObservationRay(
                    t=float(ts[i]),
                    origin_world=origins[i],
                    direction_world=dirs[i],
                    u=float(uv[i, 0]),
                    v=float(uv[i, 1]),
                    normalized_xy=norm_xy[i],
                    frame=int(frames[i]) if frames is not None else None,
                    conf=float(confs[i]) if confs is not None else None,
                )
            )
        return rays


def ray_ground_intersection(
    origin_world: np.ndarray,
    direction_world: np.ndarray,
    ground_y: float = 0.0,
) -> Optional[np.ndarray]:
    """
    Intersect a forward 3D ray r(s) = origin + s * direction (s > 0) with horizontal plane Y_w = ground_y.
    Returns 3D intersection point or None if ray is parallel to or points away from the ground plane.
    """
    origin = np.asarray(origin_world, dtype=np.float64).reshape(3)
    direction = np.asarray(direction_world, dtype=np.float64).reshape(3)
    dy = float(direction[1])
    if abs(dy) < 1e-9:
        return None
    s = (float(ground_y) - float(origin[1])) / dy
    if s <= 0.0:
        return None
    return origin + s * direction
