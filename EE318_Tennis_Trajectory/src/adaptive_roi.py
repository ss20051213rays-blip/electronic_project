"""
Extension A: Motion-prior-guided high-resolution adaptive ROI cropping & FSM.

Crops an adaptive high-resolution patch (default 384x216 on 1080p/720p) directly
from the raw uncompressed frame centered on the EKF-predicted pixel location,
resizes to TrackNet input size (640x360) for 3.33x–5.0x spatial resolution gain,
maps sub-pixel detections back via exact 2x3 inverse affine transformation, and
manages the 4-state Coarse-to-Fine Finite State Machine (COLD_SEARCH, WARM_UP,
FINE_ROI_TRACK, DEGRADED_COARSE).
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Optional, Tuple

import cv2
import numpy as np


class RoiState(str, Enum):
    """Coarse-to-fine ROI tracking states."""

    COLD_SEARCH = "COLD_SEARCH"
    WARM_UP = "WARM_UP"
    FINE_ROI_TRACK = "FINE_ROI_TRACK"
    DEGRADED_COARSE = "DEGRADED_COARSE"


class AdaptiveRoiManager:
    """
    Manages dynamic high-resolution ROI cropping, affine coordinate inversion,
    and coarse-to-fine tracking state transitions.
    """

    def __init__(
        self,
        orig_shape: Tuple[int, int] = (1080, 1920),
        target_shape: Tuple[int, int] = (360, 640),
        base_roi_size: Tuple[int, int] = (216, 384),
        max_roi_width: int = 576,
        k_cov: float = 3.0,
        n_init: int = 3,
        pos_trace_lock_threshold: float = 0.05,
        pos_trace_degrade_threshold: float = 0.15,
        pos_trace_reset_threshold: float = 1.0,
        max_consecutive_misses: int = 2,
        max_coast_frames: int = 15,
        max_warmup_speed_px_s: float = 3000.0,
        edge_margin_ratio: float = 0.5,
    ) -> None:
        self.H_orig, self.W_orig = int(orig_shape[0]), int(orig_shape[1])
        self.H_in, self.W_in = int(target_shape[0]), int(target_shape[1])
        self.base_h, self.base_w = int(base_roi_size[0]), int(base_roi_size[1])

        if self.H_orig <= 0 or self.W_orig <= 0:
            raise ValueError("orig_shape dimensions must be strictly positive.")
        if self.H_in <= 0 or self.W_in <= 0:
            raise ValueError("target_shape dimensions must be strictly positive.")
        if self.base_h <= 0 or self.base_w <= 0:
            raise ValueError("base_roi_size dimensions must be strictly positive.")
        if self.base_h > self.H_orig or self.base_w > self.W_orig:
            raise ValueError("base_roi_size must fit inside orig_shape.")

        self.max_roi_width = int(max_roi_width)
        self.k_cov = float(k_cov)
        self.n_init = int(n_init)
        self.pos_trace_lock_threshold = float(pos_trace_lock_threshold)
        self.pos_trace_degrade_threshold = float(pos_trace_degrade_threshold)
        self.pos_trace_reset_threshold = float(pos_trace_reset_threshold)
        self.max_consecutive_misses = int(max_consecutive_misses)
        self.max_coast_frames = int(max_coast_frames)
        self.max_warmup_speed_px_s = float(max_warmup_speed_px_s)
        self.edge_margin_ratio = float(edge_margin_ratio)

        aspect_gcd = math.gcd(self.W_in, self.H_in)
        self._aspect_w_step = self.W_in // aspect_gcd
        self._aspect_h_step = self.H_in // aspect_gcd

        self.state: RoiState = RoiState.COLD_SEARCH
        self.warmup_count: int = 0
        self.last_warmup_uv: Optional[Tuple[float, float]] = None
        self.consecutive_misses: int = 0
        self.coast_frames: int = 0

    def reset(self) -> None:
        """Reset FSM back to COLD_SEARCH and clear counters."""
        self.state = RoiState.COLD_SEARCH
        self.warmup_count = 0
        self.last_warmup_uv = None
        self.consecutive_misses = 0
        self.coast_frames = 0

    def local_zoom_factor(self, roi_width: Optional[int] = None) -> float:
        """Optical magnification M_eff = W_in / W_box."""
        w = float(self.base_w if roi_width is None else roi_width)
        return float(self.W_in) / w

    def effective_magnification(self, roi_width: Optional[int] = None) -> float:
        """Spatial sampling gain vs global resize: (W_in / W_box) / (W_in / W_orig) = W_orig / W_box."""
        w = float(self.base_w if roi_width is None else roi_width)
        return float(self.W_orig) / w

    def compute_adaptive_box(
        self,
        sigma_u: float = 0.0,
        sigma_v: float = 0.0,
        v_px: float = 0.0,
        a_px: float = 0.0,
        dt: float = 1.0 / 30.0,
    ) -> Tuple[int, int]:
        """
        Compute dynamic ROI width/height (w, h) preserving target aspect ratio.
        """
        dt_val = max(0.0, float(dt))
        w_req = max(float(self.base_w), self.k_cov * float(sigma_u) + abs(float(v_px)) * dt_val)
        h_req = max(
            float(self.base_h),
            self.k_cov * float(sigma_v) + abs(float(v_px)) * dt_val + 0.5 * abs(float(a_px)) * (dt_val ** 2),
        )

        aspect = float(self.W_in) / float(self.H_in)
        w_target = max(w_req, h_req * aspect, float(self.base_w))

        # Round up to exact integer multiple preserving W_in:H_in ratio (e.g., 16:9)
        steps = max(1, int(math.ceil(w_target / float(self._aspect_w_step))))
        w_box = steps * self._aspect_w_step
        h_box = steps * self._aspect_h_step

        # Clamp within raw frame dimensions while keeping aspect ratio intact
        max_steps = min(self.W_orig // self._aspect_w_step, self.H_orig // self._aspect_h_step)
        if steps > max_steps and max_steps >= 1:
            w_box = max_steps * self._aspect_w_step
            h_box = max_steps * self._aspect_h_step

        w_box = max(min(w_box, self.W_orig), min(self.base_w, self.W_orig))
        h_box = max(min(h_box, self.H_orig), min(self.base_h, self.H_orig))
        return int(w_box), int(h_box)

    def compute_roi_bbox(
        self,
        center_pred: Tuple[float, float],
        roi_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[int, int, int, int]:
        """Compute clamped (u1, v1, w, h) bounding box in raw frame coordinates."""
        w, h = (self.base_w, self.base_h) if roi_size is None else (int(roi_size[0]), int(roi_size[1]))
        w = max(1, min(w, self.W_orig))
        h = max(1, min(h, self.H_orig))

        cx = float(center_pred[0])
        cy = float(center_pred[1])
        u1 = int(np.clip(round(cx - w / 2.0), 0, self.W_orig - w))
        v1 = int(np.clip(round(cy - h / 2.0), 0, self.H_orig - h))
        return u1, v1, w, h

    def crop_patch(
        self,
        frame_full: np.ndarray,
        center_pred: Tuple[float, float],
        roi_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """
        Crop high-resolution patch from raw frame and resize to TrackNet input size (W_in, H_in).
        Supports both 2D grayscale (H, W) and 3D color (H, W, C) frames.
        """
        u1, v1, w, h = self.compute_roi_bbox(center_pred, roi_size=roi_size)
        patch_raw = frame_full[v1 : v1 + h, u1 : u1 + w]
        patch_input = cv2.resize(patch_raw, (self.W_in, self.H_in), interpolation=cv2.INTER_LINEAR)
        return patch_input, (u1, v1, w, h)

    def prepare_input(
        self,
        frame_full: np.ndarray,
        center_pred: Optional[Tuple[float, float]] = None,
        roi_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int], bool]:
        """
        Prepare network input based on current FSM state.
        Returns (resized_input, roi_bbox, is_fine_roi).
        """
        if self.state == RoiState.FINE_ROI_TRACK and center_pred is not None:
            patch, bbox = self.crop_patch(frame_full, center_pred, roi_size=roi_size)
            return patch, bbox, True

        resized = cv2.resize(frame_full, (self.W_in, self.H_in), interpolation=cv2.INTER_LINEAR)
        return resized, (0, 0, self.W_orig, self.H_orig), False

    def get_inverse_affine_matrix(self, roi_bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Build 2x3 inverse affine transform matrix M mapping local (W_in, H_in)
        coordinates back to global (W_orig, H_orig) pixel coordinates.
        """
        u1, v1, w, h = roi_bbox
        sx = float(w) / float(self.W_in)
        sy = float(h) / float(self.H_in)
        return np.array(
            [
                [sx, 0.0, float(u1)],
                [0.0, sy, float(v1)],
            ],
            dtype=np.float64,
        )

    def map_to_global(
        self,
        local_coord: Tuple[float, float],
        roi_bbox: Tuple[int, int, int, int],
    ) -> Tuple[float, float]:
        """Map a single (x_local, y_local) point back to global pixel coordinates."""
        lx, ly = float(local_coord[0]), float(local_coord[1])
        M = self.get_inverse_affine_matrix(roi_bbox)
        gx = M[0, 0] * lx + M[0, 2]
        gy = M[1, 1] * ly + M[1, 2]
        return float(gx), float(gy)

    def map_points_to_global(
        self,
        local_points: np.ndarray,
        roi_bbox: Tuple[int, int, int, int],
    ) -> np.ndarray:
        """Vectorized affine inverse mapping for (N, 2) local points."""
        pts = np.asarray(local_points, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return pts.copy()
        M = self.get_inverse_affine_matrix(roi_bbox)
        return pts @ M[:, :2].T + M[:, 2]

    def is_near_edge(
        self,
        center_pred: Tuple[float, float],
        roi_size: Optional[Tuple[int, int]] = None,
    ) -> bool:
        """Check whether predicted center is closer than edge_margin_ratio * box_dim to border."""
        w, h = (self.base_w, self.base_h) if roi_size is None else (int(roi_size[0]), int(roi_size[1]))
        cx, cy = float(center_pred[0]), float(center_pred[1])
        margin_x = self.edge_margin_ratio * float(w)
        margin_y = self.edge_margin_ratio * float(h)
        return bool(
            cx < margin_x
            or cx > float(self.W_orig) - margin_x
            or cy < margin_y
            or cy > float(self.H_orig) - margin_y
        )

    def update_fsm(
        self,
        detected: bool,
        pos_cov_trace: Optional[float] = None,
        center_pred: Optional[Tuple[float, float]] = None,
        roi_width: Optional[int] = None,
        obs_uv: Optional[Tuple[float, float]] = None,
        dt: float = 1.0 / 30.0,
        mahalanobis_ok: bool = True,
        ekf_initialized: bool = False,
    ) -> RoiState:
        """
        Execute one step of the 4-state Coarse-to-Fine FSM.
        """
        valid_obs = bool(detected and mahalanobis_ok)

        if self.state == RoiState.COLD_SEARCH:
            if valid_obs:
                self.state = RoiState.WARM_UP
                self.warmup_count = 1
                self.last_warmup_uv = (float(obs_uv[0]), float(obs_uv[1])) if obs_uv is not None else None
                self.consecutive_misses = 0
                self.coast_frames = 0
            return self.state

        if self.state == RoiState.WARM_UP:
            if not valid_obs:
                self.reset()
                return self.state

            if obs_uv is not None and self.last_warmup_uv is not None and dt > 0.0:
                speed = math.hypot(
                    float(obs_uv[0]) - self.last_warmup_uv[0],
                    float(obs_uv[1]) - self.last_warmup_uv[1],
                ) / float(dt)
                if speed > self.max_warmup_speed_px_s:
                    self.reset()
                    return self.state

            self.warmup_count += 1
            if obs_uv is not None:
                self.last_warmup_uv = (float(obs_uv[0]), float(obs_uv[1]))

            cov_ok = pos_cov_trace is None or pos_cov_trace <= self.pos_trace_lock_threshold
            if self.warmup_count >= self.n_init and ekf_initialized and cov_ok:
                self.state = RoiState.FINE_ROI_TRACK
                self.consecutive_misses = 0
                self.coast_frames = 0
            return self.state

        if self.state == RoiState.FINE_ROI_TRACK:
            if valid_obs:
                self.consecutive_misses = 0
            else:
                self.consecutive_misses += 1

            roi_size = None
            if roi_width is not None:
                roi_h = int(round(float(roi_width) * float(self.H_in) / float(self.W_in)))
                roi_size = (int(roi_width), roi_h)

            trigger_miss = self.consecutive_misses >= self.max_consecutive_misses
            trigger_cov = pos_cov_trace is not None and pos_cov_trace > self.pos_trace_degrade_threshold
            trigger_width = roi_width is not None and int(roi_width) > self.max_roi_width
            trigger_edge = (
                center_pred is not None
                and self.edge_margin_ratio > 0.0
                and self.is_near_edge(center_pred, roi_size=roi_size)
            )

            if trigger_miss or trigger_cov or trigger_width or trigger_edge:
                self.state = RoiState.DEGRADED_COARSE
                self.coast_frames = self.consecutive_misses
            return self.state

        # RoiState.DEGRADED_COARSE
        if valid_obs:
            self.consecutive_misses = 0
            self.coast_frames = 0
            if pos_cov_trace is None or pos_cov_trace <= self.pos_trace_degrade_threshold:
                self.state = RoiState.FINE_ROI_TRACK
            return self.state

        self.coast_frames += 1
        if self.coast_frames > self.max_coast_frames or (
            pos_cov_trace is not None and pos_cov_trace > self.pos_trace_reset_threshold
        ):
            self.reset()
        return self.state
