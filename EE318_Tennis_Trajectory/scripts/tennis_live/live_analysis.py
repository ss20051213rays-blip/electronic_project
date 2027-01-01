"""Experimental Tennis Live analysis; no camera, UI, or file writes in this module."""

from collections import deque
from dataclasses import dataclass, replace
from threading import Condition, Thread
from time import monotonic_ns
from typing import Optional

import numpy as np

from src.camera_geometry import CameraModel
from src.mono_tracker import MonoBallTracker
from src.trajectory_fitter import GravityTrajectoryFitter


@dataclass(frozen=True)
class Frame:
    index: int
    captured_ns: int
    gray: np.ndarray


@dataclass(frozen=True)
class Result:
    frame: Frame
    track_state: str
    fit_status: str
    observation_count: int
    uv: Optional[tuple] = None
    xyz_m: Optional[tuple] = None
    landing_xz_m: Optional[tuple] = None
    landing_uv: Optional[tuple] = None
    forecast_ms: Optional[float] = None
    available_ns: int = 0

    def timing_record(self):
        """Keep numeric telemetry without retaining the large source image."""
        return (self.frame.index, self.frame.captured_ns, self.available_ns, self.track_state,
                self.fit_status, self.observation_count, *(self.uv or (None,)*2),
                *(self.xyz_m or (None,)*3), *(self.landing_xz_m or (None,)*2), self.forecast_ms)


def camera_from_snapshot(calibration):
    intrinsics, pose = calibration['intrinsics'], calibration['extrinsic_current']
    return CameraModel(intrinsics['camera_matrix'], intrinsics['dist_coeffs'], pose['rvec'], pose['tvec'],
                       resolution=(1280, 720))


class LiveAnalyzer:
    """Use a recent LOCKED-only window; disappearance clears it, not a bounce detector."""

    def __init__(self, camera, tracker=None, fitter=None):
        self.camera = camera
        self.tracker = MonoBallTracker() if tracker is None else tracker
        self.fitter = GravityTrajectoryFitter() if fitter is None else fitter
        self.observations = deque(maxlen=90)
        self.first_ns = self.prev_ns = None

    def process(self, frame):
        now = frame.captured_ns
        dt = (now - self.prev_ns) * 1e-9 if self.prev_ns is not None else 1/120
        if dt <= 0:
            raise ValueError('Analysis requires monotonic frame timestamps')
        if self.first_ns is None:
            self.first_ns = now
        self.prev_ns = now
        t = (now - self.first_ns) * 1e-9
        u, v, _, state, _ = self.tracker.process_frame(frame.gray, dt=dt)

        # These are prototype bounds, not a validated flight/impact segmentation rule.
        while self.observations and t - self.observations[0][0] > .75:
            self.observations.popleft()
        if state != 'LOCKED':
            if state != 'COAST':
                self.observations.clear()
            return Result(frame, state, 'NO_NEW_OBSERVATION', len(self.observations))
        if self.observations and t - self.observations[-1][0] > .12:
            self.observations.clear()
        self.observations.append((t, (float(u), float(v))))
        count = len(self.observations)
        uv = (float(u), float(v))
        if count < self.fitter.min_observations:
            return Result(frame, state, 'INSUFFICIENT_OBSERVATIONS', count, uv)
        times, pixels = zip(*self.observations)
        if times[-1] - times[0] < self.fitter.min_time_span_s:
            return Result(frame, state, 'INSUFFICIENT_TIME_SPAN', count, uv)
        fit = self.fitter.fit_from_pixels(times, pixels, self.camera)
        if not fit.success:
            return Result(frame, state, fit.status, count, uv)
        xyz = tuple(map(float, fit.position_at(t)))
        forecast_ms = (fit.landing_time - t) * 1000
        if forecast_ms <= 0:
            return Result(frame, state, 'PAST', count, uv, xyz)

        landing = tuple(float(fit.landing_point[i]) for i in (0, 2))
        projected, _, in_bounds = self.camera.project_points(fit.landing_point, return_visibility=True)
        landing_uv = tuple(map(float, projected)) if in_bounds else None
        return Result(frame, state, fit.status, count, uv, xyz, landing, landing_uv, forecast_ms)


class LatestFrameLane:
    """One in-flight and one pending frame. Replaced work never affects raw capture."""

    def __init__(self, analyzer, max_recorded):
        self._analyzer = analyzer
        self._condition = Condition()
        self._next = self._latest = None
        self._closed = False
        self._records = deque(maxlen=max_recorded)
        self.error = None
        self.submitted = self.processed = self.replaced = 0
        self._thread = Thread(target=self._run, name='tennis-live-analysis', daemon=True)
        self._thread.start()

    def submit(self, frame):
        with self._condition:
            if self._closed or self.error is not None:
                return False
            if self._next is not None:
                self.replaced += 1
            self._next = frame
            self.submitted += 1
            self._condition.notify()
            return True

    def latest(self):
        with self._condition:
            return self._latest

    def records(self):
        with self._condition:
            return tuple(self._records)

    def close(self, timeout=2.):
        with self._condition:
            self._closed = True
            self._condition.notify()
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._next is not None or self._closed)
                if self._next is None:
                    return
                frame, self._next = self._next, None
            try:
                result = self._analyzer.process(frame)
            except Exception as error:
                with self._condition:
                    self.error = f'{type(error).__name__}: {error}'
                    self._closed = True
                    self._next = None
                return
            with self._condition:
                self._latest = replace(result, available_ns=monotonic_ns())
                if frame.index >= 0:
                    self._records.append(self._latest.timing_record())
                self.processed += 1
