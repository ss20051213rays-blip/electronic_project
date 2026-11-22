"""
3D projectile physics simulator and monocular synthetic observation generator (Stage 4).

Generates ground-truth ballistic trajectories under constant gravity g_vec = [0, -g, 0]
and projects them through a calibrated CameraModel (using cv2.projectPoints) with optional
pixel noise, missed detections (dropouts), timestamp jitter, and partial observation windows.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    from src.camera_geometry import CameraModel, ObservationRay
except ImportError:
    from camera_geometry import CameraModel, ObservationRay


STANDARD_GRAVITY = 9.81


@dataclass(frozen=True)
class ProjectileTruth:
    """Exact analytical 3D ballistic trajectory under uniform gravity along -Y_w."""

    p0_world: np.ndarray  # shape (3,) at t = t0
    v0_world: np.ndarray  # shape (3,) at t = t0
    t0: float = 0.0
    gravity: float = STANDARD_GRAVITY
    ground_y: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "p0_world", np.asarray(self.p0_world, dtype=np.float64).reshape(3)
        )
        object.__setattr__(
            self, "v0_world", np.asarray(self.v0_world, dtype=np.float64).reshape(3)
        )
        if self.gravity <= 0.0:
            raise ValueError("gravity must be strictly positive.")

    def position_at(self, t: float | np.ndarray) -> np.ndarray:
        """Compute exact 3D world position(s) at timestamp(s) t."""
        dt = np.asarray(t, dtype=np.float64) - self.t0
        g_vec = np.array([0.0, -self.gravity, 0.0], dtype=np.float64)
        if dt.ndim == 0:
            return self.p0_world + self.v0_world * float(dt) + 0.5 * g_vec * (float(dt) ** 2)
        dt_col = dt.reshape(-1, 1)
        return self.p0_world + self.v0_world * dt_col + 0.5 * g_vec * (dt_col ** 2)

    def velocity_at(self, t: float | np.ndarray) -> np.ndarray:
        """Compute exact 3D world velocity at timestamp(s) t."""
        dt = np.asarray(t, dtype=np.float64) - self.t0
        g_vec = np.array([0.0, -self.gravity, 0.0], dtype=np.float64)
        if dt.ndim == 0:
            return self.v0_world + g_vec * float(dt)
        return self.v0_world + g_vec * dt.reshape(-1, 1)

    def apex_time(self) -> float:
        """Timestamp when vertical velocity reaches zero."""
        return self.t0 + float(self.v0_world[1]) / self.gravity

    def apex_point(self) -> np.ndarray:
        """3D world point at trajectory apex."""
        return self.position_at(self.apex_time())

    def landing_time(self) -> Optional[float]:
        """
        Compute the physically valid descending impact time t_land > t0 where Y_w(t) = ground_y.
        Returns None if the trajectory never intersects ground_y while descending after t0.
        """
        y0 = float(self.p0_world[1])
        vy0 = float(self.v0_world[1])
        disc = vy0 * vy0 + 2.0 * self.gravity * (y0 - self.ground_y)
        if disc < 0.0:
            return None
        sqrt_disc = float(np.sqrt(disc))
        dt_land = (vy0 + sqrt_disc) / self.gravity
        if dt_land <= 0.0:
            return None
        return self.t0 + dt_land

    def landing_point(self) -> Optional[np.ndarray]:
        """Exact 3D landing point [X_land, ground_y, Z_land], or None if no valid impact."""
        t_land = self.landing_time()
        if t_land is None:
            return None
        pt = self.position_at(t_land)
        pt[1] = self.ground_y
        return pt


@dataclass
class SyntheticTrajectoryResult:
    """Bundle of ground truth, clean/noisy 2D observations, rays, and Stage 2 CSV rows."""

    truth: ProjectileTruth
    camera: CameraModel
    frame_indices: np.ndarray
    timestamps_true: np.ndarray
    timestamps_observed: np.ndarray
    positions_world: np.ndarray
    pixels_clean: np.ndarray
    pixels_noisy: np.ndarray
    in_front_mask: np.ndarray
    in_bounds_mask: np.ndarray
    valid_mask: np.ndarray
    rays: List[ObservationRay]
    detections_rows: List[Dict[str, object]]

    @property
    def valid_timestamps(self) -> np.ndarray:
        return self.timestamps_observed[self.valid_mask]

    @property
    def valid_pixels(self) -> np.ndarray:
        return self.pixels_noisy[self.valid_mask]

    @property
    def valid_pixels_clean(self) -> np.ndarray:
        return self.pixels_clean[self.valid_mask]

    def save_detections_csv(self, csv_path: str | Path) -> Path:
        """Export observations in Stage 2 standard 7-column CSV schema."""
        out_path = Path(csv_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["frame", "t", "u", "v", "conf", "status", "detector_version"]
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in self.detections_rows:
                writer.writerow(row)
        return out_path


def simulate_monocular_trajectory(
    truth: ProjectileTruth,
    camera: CameraModel,
    fps: float = 30.0,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    duration_s: Optional[float] = None,
    pixel_noise_std: float = 0.0,
    dropout_rate: float = 0.0,
    dropout_indices: Optional[Sequence[int]] = None,
    timestamp_jitter_std: float = 0.0,
    warmup_frames: int = 0,
    check_image_bounds: bool = True,
    rng_seed: Optional[int] = 42,
    detector_version: str = "SyntheticSim_v1",
) -> SyntheticTrajectoryResult:
    """
    Simulate a monocular camera observing a 3D ballistic trajectory.

    Parameters:
        truth: Exact ProjectileTruth specification.
        camera: Calibrated CameraModel (projections verified via cv2.projectPoints).
        fps: Frame sampling rate in Hz.
        start_time: Start timestamp (defaults to truth.t0).
        end_time: End timestamp (defaults to landing_time - 1/(2*fps) or start_time + duration_s).
        duration_s: Optional observation window duration from start_time.
        pixel_noise_std: Standard deviation of isotropic Gaussian 2D pixel noise (px).
        dropout_rate: Random frame miss probability in [0, 1).
        dropout_indices: Optional explicit 0-based frame indices to mark as missed.
        timestamp_jitter_std: Standard deviation of per-frame timestamp perturbation (s).
            Enforces strictly non-decreasing timestamps after jitter.
        warmup_frames: Number of leading frames tagged as 'insufficient_frames' (Stage 2 style).
        check_image_bounds: If True, out-of-frame projections are marked missed.
        rng_seed: Random seed for full reproducibility.
    """
    if fps <= 0.0:
        raise ValueError("fps must be strictly positive.")
    if not (0.0 <= dropout_rate < 1.0):
        raise ValueError("dropout_rate must be in [0, 1).")

    rng = np.random.default_rng(rng_seed)

    t_start = truth.t0 if start_time is None else float(start_time)
    t_land = truth.landing_time()

    if duration_s is not None:
        t_end = t_start + float(duration_s)
    elif end_time is not None:
        t_end = float(end_time)
    elif t_land is not None:
        # Stop just before or at ground contact so ball stays airborne
        t_end = max(t_start, t_land - 1e-4)
    else:
        t_end = t_start + 1.0

    dt = 1.0 / float(fps)
    n_steps = int(np.floor((t_end - t_start) / dt + 1e-9)) + 1
    frame_indices = np.arange(n_steps, dtype=np.int64)
    timestamps_true = t_start + frame_indices.astype(np.float64) * dt

    # 3D ground truth positions
    positions_world = truth.position_at(timestamps_true)

    # Exact 2D projection via cv2.projectPoints
    pixels_clean, in_front_mask, in_bounds_mask = camera.project_points(
        positions_world, return_visibility=True
    )

    # Inject isotropic Gaussian pixel noise
    if pixel_noise_std > 0.0:
        noise = rng.normal(0.0, pixel_noise_std, size=pixels_clean.shape)
        pixels_noisy = pixels_clean + noise
    else:
        pixels_noisy = pixels_clean.copy()

    # Inject timestamp jitter while keeping timestamps physically monotonic
    if timestamp_jitter_std > 0.0:
        jitter = rng.normal(0.0, timestamp_jitter_std, size=timestamps_true.shape)
        timestamps_obs = timestamps_true + jitter
        for i in range(1, len(timestamps_obs)):
            if timestamps_obs[i] <= timestamps_obs[i - 1]:
                timestamps_obs[i] = timestamps_obs[i - 1] + 1e-5
    else:
        timestamps_obs = timestamps_true.copy()

    # Visibility & dropout masks
    visible = in_bounds_mask.copy() if check_image_bounds else in_front_mask.copy()
    dropped = np.zeros(n_steps, dtype=bool)
    if dropout_rate > 0.0:
        dropped |= rng.random(n_steps) < dropout_rate
    if dropout_indices is not None:
        for idx in dropout_indices:
            if 0 <= int(idx) < n_steps:
                dropped[int(idx)] = True

    warmup_mask = np.zeros(n_steps, dtype=bool)
    if warmup_frames > 0:
        warmup_mask[: min(int(warmup_frames), n_steps)] = True

    valid_mask = visible & (~dropped) & (~warmup_mask)

    # Build ObservationRay list for valid detections
    valid_indices = np.where(valid_mask)[0]
    rays: List[ObservationRay] = []
    if len(valid_indices) > 0:
        origins, dirs, norm_xy = camera.pixels_to_rays(pixels_noisy[valid_indices])
        for k, idx in enumerate(valid_indices):
            rays.append(
                ObservationRay(
                    t=float(timestamps_obs[idx]),
                    origin_world=origins[k],
                    direction_world=dirs[k],
                    u=float(pixels_noisy[idx, 0]),
                    v=float(pixels_noisy[idx, 1]),
                    normalized_xy=norm_xy[k],
                    frame=int(frame_indices[idx]),
                    conf=220.0,
                )
            )

    # Build Stage 2 standard 7-column detection rows
    detections_rows: List[Dict[str, object]] = []
    for i in range(n_steps):
        if warmup_mask[i]:
            detections_rows.append(
                {
                    "frame": int(frame_indices[i]),
                    "t": f"{timestamps_obs[i]:.6f}",
                    "u": "",
                    "v": "",
                    "conf": "0",
                    "status": "insufficient_frames",
                    "detector_version": detector_version,
                }
            )
        elif valid_mask[i]:
            detections_rows.append(
                {
                    "frame": int(frame_indices[i]),
                    "t": f"{timestamps_obs[i]:.6f}",
                    "u": f"{pixels_noisy[i, 0]:.4f}",
                    "v": f"{pixels_noisy[i, 1]:.4f}",
                    "conf": "220",
                    "status": "detected",
                    "detector_version": detector_version,
                }
            )
        else:
            detections_rows.append(
                {
                    "frame": int(frame_indices[i]),
                    "t": f"{timestamps_obs[i]:.6f}",
                    "u": "",
                    "v": "",
                    "conf": "0",
                    "status": "missed",
                    "detector_version": detector_version,
                }
            )

    return SyntheticTrajectoryResult(
        truth=truth,
        camera=camera,
        frame_indices=frame_indices,
        timestamps_true=timestamps_true,
        timestamps_observed=timestamps_obs,
        positions_world=positions_world,
        pixels_clean=pixels_clean,
        pixels_noisy=pixels_noisy,
        in_front_mask=in_front_mask,
        in_bounds_mask=in_bounds_mask,
        valid_mask=valid_mask,
        rays=rays,
        detections_rows=detections_rows,
    )


def create_standard_court_cameras(
    resolution: Tuple[int, int] = (1920, 1080),
    with_distortion: bool = True,
) -> Dict[str, CameraModel]:
    """
    Create a suite of realistic indoor/court camera viewpoints for multi-viewpoint testing.
    Court target region is centered around (1.0, 0.8, 2.5) m matching field_layout.json.
    """
    w, h = resolution
    K = np.array(
        [[1100.0, 0.0, w / 2.0], [0.0, 1100.0, h / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    D = (
        np.array([-0.18, 0.06, 0.0012, -0.0008, -0.012], dtype=np.float64)
        if with_distortion
        else np.zeros(5, dtype=np.float64)
    )
    target = np.array([1.0, 0.8, 2.5], dtype=np.float64)

    return {
        "side_elevated": CameraModel.from_look_at(
            camera_pos_world=[5.5, 2.4, 2.2],
            target_world=target,
            camera_matrix=K,
            dist_coeffs=D,
            resolution=resolution,
        ),
        "baseline_elevated": CameraModel.from_look_at(
            camera_pos_world=[1.0, 2.8, -3.5],
            target_world=target,
            camera_matrix=K,
            dist_coeffs=D,
            resolution=resolution,
        ),
        "corner_oblique": CameraModel.from_look_at(
            camera_pos_world=[-3.2, 2.2, -1.8],
            target_world=target,
            camera_matrix=K,
            dist_coeffs=D,
            resolution=resolution,
        ),
        "high_angle": CameraModel.from_look_at(
            camera_pos_world=[3.5, 4.5, -1.5],
            target_world=target,
            camera_matrix=K,
            dist_coeffs=D,
            resolution=resolution,
        ),
    }
