"""
Extension C: Motion-blur streak morphology-aware heatmap decoder.

Implements:
- Speed-adaptive dynamic heatmap thresholding:
    tau_dyn = clamp(tau_base - kappa_v * (||v_px|| / v_ref), tau_min, tau_base)
- Connected-component segmentation isolating multiple candidate blobs.
- Intensity-weighted spatial first moments (unbiased sub-pixel mid-exposure centroid)
  and second central moments (principal streak axis angle theta and semi-axes a, b).
- Principal-axis collinearity gate against predicted 2D velocity vector
  |e_streak . v_norm| >= cos(25 deg) for genuinely elongated high-speed streaks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np


@dataclass
class StreakCandidate:
    """Extracted connected-component streak candidate from TrackNet heatmap."""

    center: Tuple[float, float]
    theta: float
    e_streak: Tuple[float, float]
    max_conf: float
    m00: float
    area_px: int
    major_axis: float
    minor_axis: float
    elongation: float
    collinearity: Optional[float]
    collinearity_ok: bool


@dataclass
class StreakDecodeResult:
    """Result returned by StreakMomentDecoder.decode()."""

    center: Optional[Tuple[float, float]]
    theta: Optional[float]
    e_streak: Optional[Tuple[float, float]]
    max_conf: float
    threshold: float
    major_axis: float = 0.0
    minor_axis: float = 0.0
    elongation: float = 1.0
    collinearity: Optional[float] = None
    accepted: bool = False
    reason: str = ""
    candidates: List[StreakCandidate] = field(default_factory=list)


class StreakMomentDecoder:
    """
    Connected-component second-moment sub-pixel decoder for TrackNet heatmaps.
    """

    def __init__(
        self,
        base_thresh: float = 100.0,
        min_thresh: float = 45.0,
        v_ref: float = 300.0,
        kappa_v: float = 40.0,
        min_pixels: int = 2,
        collinearity_max_angle_deg: float = 25.0,
        min_elongation_for_dir_gate: float = 1.35,
        min_speed_for_dir_gate: float = 120.0,
    ) -> None:
        self.base_thresh = float(base_thresh)
        self.min_thresh = float(min_thresh)
        self.v_ref = float(v_ref)
        self.kappa_v = float(kappa_v)
        self.min_pixels = int(min_pixels)
        self.collinearity_max_angle_deg = float(collinearity_max_angle_deg)
        self.collinearity_cos_thresh = math.cos(math.radians(self.collinearity_max_angle_deg))
        self.min_elongation_for_dir_gate = float(min_elongation_for_dir_gate)
        self.min_speed_for_dir_gate = float(min_speed_for_dir_gate)

    def compute_dynamic_threshold(self, velocity_px_mag: float) -> float:
        """Compute speed-adaptive heatmap threshold tau_dyn in [min_thresh, base_thresh]."""
        v_mag = abs(float(velocity_px_mag))
        tau = self.base_thresh - self.kappa_v * (v_mag / max(1e-6, self.v_ref))
        return float(np.clip(tau, self.min_thresh, self.base_thresh))

    @staticmethod
    def _parse_velocity(
        velocity_px: Optional[Union[float, Sequence[float], np.ndarray]],
    ) -> Tuple[float, Optional[Tuple[float, float]]]:
        if velocity_px is None:
            return 0.0, None
        if isinstance(velocity_px, (int, float, np.floating, np.integer)):
            return abs(float(velocity_px)), None
        arr = np.asarray(velocity_px, dtype=np.float64).reshape(-1)
        if arr.size == 1:
            return abs(float(arr[0])), None
        if arr.size >= 2:
            vx, vy = float(arr[0]), float(arr[1])
            mag = math.hypot(vx, vy)
            if mag > 1e-6:
                return mag, (vx / mag, vy / mag)
            return 0.0, None
        return 0.0, None

    def decode_candidates(
        self,
        heatmap: np.ndarray,
        velocity_px: Optional[Union[float, Sequence[float], np.ndarray]] = None,
    ) -> Tuple[List[StreakCandidate], float]:
        """
        Segment all connected components above tau_dyn and compute intensity-weighted
        first & second central moments for each component independently.
        """
        v_mag, v_norm = self._parse_velocity(velocity_px)
        thresh = self.compute_dynamic_threshold(v_mag)

        hm = np.asarray(heatmap, dtype=np.float64)
        if hm.ndim == 3:
            hm = hm[..., 0]
        if hm.ndim != 2:
            raise ValueError(f"Expected 2D heatmap, got shape {hm.shape}")

        mask = (hm >= thresh).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

        candidates: List[StreakCandidate] = []
        for lbl in range(1, num_labels):
            area_stat = int(stats[lbl, cv2.CC_STAT_AREA])
            if area_stat < self.min_pixels:
                continue
            x0 = int(stats[lbl, cv2.CC_STAT_LEFT])
            y0 = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])

            sub_labels = labels[y0 : y0 + bh, x0 : x0 + bw]
            sub_ys, sub_xs = np.where(sub_labels == lbl)
            area = int(sub_xs.size)
            if area < self.min_pixels:
                continue

            xs_f = (sub_xs + x0).astype(np.float64)
            ys_f = (sub_ys + y0).astype(np.float64)
            weights = hm[sub_ys + y0, sub_xs + x0]
            m00 = float(np.sum(weights))
            if m00 <= 1e-6:
                continue
            cx = float(np.sum(xs_f * weights) / m00)
            cy = float(np.sum(ys_f * weights) / m00)

            dx = xs_f - cx
            dy = ys_f - cy
            mu20 = float(np.sum((dx * dx) * weights) / m00)
            mu02 = float(np.sum((dy * dy) * weights) / m00)
            mu11 = float(np.sum((dx * dy) * weights) / m00)

            theta = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
            e_streak = (math.cos(theta), math.sin(theta))

            tr = mu20 + mu02
            disc = math.sqrt(max(0.0, (mu20 - mu02) ** 2 + 4.0 * (mu11 ** 2)))
            lam1 = max(0.0, 0.5 * (tr + disc))
            lam2 = max(0.0, 0.5 * (tr - disc))
            major_axis = 2.0 * math.sqrt(lam1)
            minor_axis = 2.0 * math.sqrt(lam2)
            elongation = math.sqrt((lam1 + 1e-6) / (lam2 + 1e-6))

            collinearity: Optional[float] = None
            collinearity_ok = True
            if v_norm is not None:
                collinearity = abs(e_streak[0] * v_norm[0] + e_streak[1] * v_norm[1])
                if v_mag >= self.min_speed_for_dir_gate and elongation >= self.min_elongation_for_dir_gate:
                    collinearity_ok = bool(collinearity >= self.collinearity_cos_thresh)

            candidates.append(
                StreakCandidate(
                    center=(cx, cy),
                    theta=float(theta),
                    e_streak=e_streak,
                    max_conf=float(np.max(weights)),
                    m00=m00,
                    area_px=area,
                    major_axis=float(major_axis),
                    minor_axis=float(minor_axis),
                    elongation=float(elongation),
                    collinearity=collinearity,
                    collinearity_ok=collinearity_ok,
                )
            )

        candidates.sort(key=lambda c: (c.collinearity_ok, c.m00, c.max_conf), reverse=True)
        return candidates, thresh

    def decode(
        self,
        heatmap: np.ndarray,
        velocity_px: Optional[Union[float, Sequence[float], np.ndarray]] = None,
        pred_center: Optional[Tuple[float, float]] = None,
    ) -> StreakDecodeResult:
        """
        Extract best valid sub-pixel ball centroid from TrackNet heatmap.
        If pred_center is provided, selects the collinearity-valid candidate nearest to pred_center;
        otherwise selects the highest total-energy (m00) valid candidate.
        """
        candidates, thresh = self.decode_candidates(heatmap, velocity_px=velocity_px)
        hm_max = float(np.max(heatmap)) if np.asarray(heatmap).size > 0 else 0.0

        if not candidates:
            return StreakDecodeResult(
                center=None,
                theta=None,
                e_streak=None,
                max_conf=hm_max,
                threshold=thresh,
                accepted=False,
                reason="No connected component above dynamic threshold",
                candidates=[],
            )

        valid = [c for c in candidates if c.collinearity_ok]
        if not valid:
            return StreakDecodeResult(
                center=None,
                theta=candidates[0].theta,
                e_streak=candidates[0].e_streak,
                max_conf=hm_max,
                threshold=thresh,
                major_axis=candidates[0].major_axis,
                minor_axis=candidates[0].minor_axis,
                elongation=candidates[0].elongation,
                collinearity=candidates[0].collinearity,
                accepted=False,
                reason="All candidates rejected by streak collinearity gate",
                candidates=candidates,
            )

        if pred_center is not None:
            px, py = float(pred_center[0]), float(pred_center[1])
            best = min(valid, key=lambda c: math.hypot(c.center[0] - px, c.center[1] - py))
        else:
            best = valid[0]

        return StreakDecodeResult(
            center=best.center,
            theta=best.theta,
            e_streak=best.e_streak,
            max_conf=best.max_conf,
            threshold=thresh,
            major_axis=best.major_axis,
            minor_axis=best.minor_axis,
            elongation=best.elongation,
            collinearity=best.collinearity,
            accepted=True,
            reason="Decoded sub-pixel streak centroid",
            candidates=candidates,
        )
