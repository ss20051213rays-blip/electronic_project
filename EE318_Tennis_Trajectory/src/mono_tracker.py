"""
Monochrome High-Speed Tennis Ball Tracker core module.

Designed for monochrome global-shutter cameras (e.g., LRCP V720P / OV9281):
- Zero dependency on RGB color; low CPU latency (~2 ms/frame offline).
- Supports far-court baseline balls (radius down to 1.8 px, area >= 10 px^2) up to near-field balls (radius <= 45 px).
- Anti-hand / anti-clutter filtering:
  * Large-body (human/arm) exclusion mask so moving limbs do not hijack tracking.
  * 3-frame track confirmation gate with minimum spatial displacement check (`min_confirm_travel`)
    to reject stationary flickering background textures (e.g. posters, light edges).
  * Strict Kalman association gate + segmented trajectory history (`segments`).
  * Distinguishes `LOCKED` (true visual observation) from `COAST` (Kalman prediction without visual measurement)
    so pseudo-label generation never leaks predicted points as ground truth.
"""

from collections import deque
import cv2
import numpy as np


class ParabolicKalman2D:
    """6-state constant-acceleration 2D Kalman filter: [x, y, vx, vy, ax, ay]."""

    def __init__(self, dt: float = 1.0 / 60.0):
        self.kf = cv2.KalmanFilter(6, 2)
        self.kf.measurementMatrix = np.array(
            [
                [1, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        )
        self.kf.processNoiseCov = np.diag([2.0, 2.0, 25.0, 25.0, 80.0, 80.0]).astype(np.float32)
        self.kf.measurementNoiseCov = np.diag([9.0, 9.0]).astype(np.float32)
        self.kf.errorCovPost = np.eye(6, dtype=np.float32) * 100.0
        self._set_dt(dt)
        self.initialized = False
        self.missed = 0

    def _set_dt(self, dt: float):
        # Express time step in 60-FPS frame units (so 1/60s -> s=1.0, 1/120s -> s=0.5).
        # This keeps state [x, y, vx, vy, ax, ay] well-conditioned in px, px/frame60, px/frame60^2.
        s = float(np.clip(dt * 60.0, 0.2, 6.0))
        h = 0.5 * s * s
        self.kf.transitionMatrix = np.array(
            [
                [1, 0, s, 0, h, 0],
                [0, 1, 0, s, 0, h],
                [0, 0, 1, 0, s, 0],
                [0, 0, 0, 1, 0, s],
                [0, 0, 0, 0, 1, 0],
                [0, 0, 0, 0, 0, 1],
            ],
            dtype=np.float32,
        )

    def reset(self):
        self.initialized = False
        self.missed = 0

    def predict(self, dt: float):
        if not self.initialized:
            return None
        self._set_dt(dt)
        pred = self.kf.predict()
        return float(pred[0, 0]), float(pred[1, 0])

    def update(self, x: float, y: float):
        meas = np.array([[np.float32(x)], [np.float32(y)]])
        if not self.initialized:
            self.kf.statePost = np.array([[x], [y], [0.0], [0.0], [0.0], [0.0]], dtype=np.float32)
            self.kf.errorCovPost = np.eye(6, dtype=np.float32) * 50.0
            self.initialized = True
            self.missed = 0
            return float(x), float(y)
        est = self.kf.correct(meas)
        self.missed = 0
        return float(est[0, 0]), float(est[1, 0])


def detect_ball_candidates(
    gray: np.ndarray,
    fg_mask: np.ndarray,
    min_area: float = 10.0,
    max_area: float = 6000.0,
    min_radius: float = 1.8,
    max_radius: float = 45.0,
    pred_pos=None,
    gate_radius: float = 120.0,
):
    """
    Find valid round moving tennis ball candidates in monochrome frame.
    Suppresses large moving human/limb regions and enforces strict gating when locked.
    """
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # 1. Identify large moving body/arm bounding boxes to avoid fragmented limb noise
    large_boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > max_area * 1.2:
            x, y, bw, bh = cv2.boundingRect(cnt)
            large_boxes.append((x - 10, y - 10, x + bw + 10, y + bh + 10))

    best_candidate = None
    best_score = -1.0
    h_img, w_img = gray.shape[:2]

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        peri = cv2.arcLength(cnt, True)
        if peri < 1e-3:
            continue

        circularity = 4.0 * np.pi * area / (peri * peri)
        if circularity < 0.52:
            continue

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0.0
        if solidity < 0.78:
            continue

        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = max(bw, bh) / max(1.0, min(bw, bh))
        if aspect > 2.2:
            continue

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        if radius < min_radius or radius > max_radius:
            continue

        # Suppress small fragments trapped inside a large moving human silhouette
        inside_person = False
        for lx0, ly0, lx1, ly1 in large_boxes:
            if lx0 <= cx <= lx1 and ly0 <= cy <= ly1:
                inside_person = True
                break
        if inside_person:
            continue

        # Strict spatial gate when already locked onto a ball
        dist_bonus = 0.0
        if pred_pos is not None:
            dist = float(np.hypot(cx - pred_pos[0], cy - pred_pos[1]))
            if dist > gate_radius:
                continue
            dist_bonus = 2.5 * (1.0 - dist / gate_radius)

        # Local brightness check
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w_img, x + bw), min(h_img, y + bh)
        patch = gray[y0:y1, x0:x1]
        mean_intensity = float(np.mean(patch)) if patch.size > 0 else 0.0

        score = circularity * 1.6 + solidity * 1.2 + (mean_intensity / 255.0) * 0.4 + dist_bonus
        if score > best_score:
            best_score = score
            best_candidate = (float(cx), float(cy), float(radius), float(circularity), float(solidity), float(score))

    return best_candidate


class MonoBallTracker:
    """
    Stateful high-speed monochrome ball tracker with:
    - 3-frame track confirmation + minimum travel check (rejects stationary flickering textures)
    - Parabolic Kalman prediction & coasting
    - Segmented trail history (`segments`) with minimum segment span filter
    """

    def __init__(
        self,
        var_threshold: float = 26.0,
        confirm_frames: int = 3,
        max_coast: int = 5,
        min_confirm_travel: float = 6.0,
        min_segment_span: float = 20.0,
        min_area: float = 10.0,
        max_area: float = 6000.0,
        min_radius: float = 1.8,
        max_radius: float = 45.0,
    ):
        self.var_threshold = var_threshold
        self.confirm_frames = confirm_frames
        self.max_coast = max_coast
        self.min_confirm_travel = min_confirm_travel
        self.min_segment_span = min_segment_span
        self.min_area = min_area
        self.max_area = max_area
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.reset_background()

    def reset_background(self):
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=150, varThreshold=self.var_threshold, detectShadows=False
        )
        self.kf = ParabolicKalman2D(dt=1.0 / 60.0)
        self.frame_idx = 0
        self.warmup_frames = 20
        self.pending_pts: list[tuple[float, float]] = []
        self.locked = False
        self.segments: deque[list[tuple[int, int]]] = deque(maxlen=12)
        self.current_segment: list[tuple[int, int]] = []

    def clear_trails(self):
        self.segments.clear()
        self.current_segment = []

    def _finish_segment(self):
        if len(self.current_segment) >= 4:
            pts = np.asarray(self.current_segment, dtype=np.float32)
            span = float(np.hypot(pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min()))
            if span >= self.min_segment_span:
                self.segments.append(list(self.current_segment))
        self.current_segment = []

    def get_all_segments(self) -> list[list[tuple[int, int]]]:
        """Return all completed valid segments plus current active segment (if valid)."""
        out = list(self.segments)
        if len(self.current_segment) >= 4:
            pts = np.asarray(self.current_segment, dtype=np.float32)
            span = float(np.hypot(pts[:, 0].max() - pts[:, 0].min(), pts[:, 1].max() - pts[:, 1].min()))
            if span >= self.min_segment_span:
                out.append(list(self.current_segment))
        return out

    def process_frame(self, frame: np.ndarray, dt: float = 1.0 / 60.0):
        """
        Process one BGR or grayscale frame.
        Returns: (x, y, radius, state_str, fg_mask)
          state_str in {"WARMUP", "SEARCHING", "LOCKED", "COAST"}
          Note: Only state_str == "LOCKED" corresponds to an actual visual detection;
          "COAST" is a pure Kalman prediction and must NEVER be used as a training label.
        """
        self.frame_idx += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

        lr = 0.15 if self.frame_idx <= self.warmup_frames else 0.008
        fg = self.bg_sub.apply(gray_blur, learningRate=lr)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.kernel_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.kernel_close)

        if self.frame_idx <= self.warmup_frames:
            return None, None, 0.0, "WARMUP", fg

        if self.locked:
            pred = self.kf.predict(dt)
            gate = 110.0 + 18.0 * self.kf.missed
            cand = detect_ball_candidates(
                gray,
                fg,
                min_area=self.min_area,
                max_area=self.max_area,
                min_radius=self.min_radius,
                max_radius=self.max_radius,
                pred_pos=pred,
                gate_radius=gate,
            )
            if cand is not None:
                cx, cy, radius, *_ = cand
                ex, ey = self.kf.update(cx, cy)
                self.current_segment.append((int(ex), int(ey)))
                if len(self.current_segment) > 90:
                    self.current_segment = self.current_segment[-90:]
                return ex, ey, radius, "LOCKED", fg
            else:
                self.kf.missed += 1
                if self.kf.missed <= self.max_coast and pred is not None:
                    px, py = pred
                    h, w = gray.shape[:2]
                    if 0 <= px < w and 0 <= py < h:
                        self.current_segment.append((int(px), int(py)))
                        return px, py, 8.0, "COAST", fg
                self.locked = False
                self.kf.reset()
                self.pending_pts.clear()
                self._finish_segment()
                return None, None, 0.0, "SEARCHING", fg
        else:
            ref_pos = self.pending_pts[-1] if self.pending_pts else None
            cand = detect_ball_candidates(
                gray,
                fg,
                min_area=self.min_area,
                max_area=self.max_area,
                min_radius=self.min_radius,
                max_radius=self.max_radius,
                pred_pos=ref_pos,
                gate_radius=120.0,
            )
            if cand is None and ref_pos is not None:
                self.pending_pts.clear()
                cand = detect_ball_candidates(
                    gray,
                    fg,
                    min_area=self.min_area,
                    max_area=self.max_area,
                    min_radius=self.min_radius,
                    max_radius=self.max_radius,
                    pred_pos=None,
                )

            if cand is not None:
                cx, cy, radius, *_ = cand
                self.pending_pts.append((cx, cy))
                if len(self.pending_pts) >= self.confirm_frames:
                    p0 = self.pending_pts[0]
                    p1 = self.pending_pts[-1]
                    travel = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
                    if travel >= self.min_confirm_travel:
                        self.kf.reset()
                        self.current_segment = []
                        ex, ey = cx, cy
                        for idx_pt, (px, py) in enumerate(self.pending_pts):
                            if idx_pt > 0:
                                self.kf.predict(dt)
                            ex, ey = self.kf.update(px, py)
                            self.current_segment.append((int(ex), int(ey)))
                        self.locked = True
                        self.pending_pts.clear()
                        return ex, ey, radius, "LOCKED", fg
                    else:
                        # Stationary flicker -> drop oldest point and keep waiting for real motion
                        self.pending_pts.pop(0)
            else:
                self.pending_pts.clear()

            return None, None, 0.0, "SEARCHING", fg
