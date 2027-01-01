"""Tennis Live analysis checks: never open the camera or call HighGUI."""

import csv
import json
import sys
from pathlib import Path
from threading import Event
from time import monotonic_ns

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'EE318_Tennis_Trajectory'))

from scripts.tennis_live.live_analysis import Frame, LatestFrameLane, LiveAnalyzer, Result, camera_from_snapshot
from src.camera_geometry import CameraModel


def test_only_locked_samples_and_no_stale_landing():
    camera = CameraModel.from_look_at(
        [0, 2, -4], [0, .8, 2.5], np.diag([700., 700., 1.]) + [[0,0,640],[0,0,360],[0,0,0]],
        resolution=(1280, 720),
    )
    t = np.arange(10) * .02
    positions = np.column_stack((.4 + 1.3*t, 1.1 + 2.1*t - .5*9.81*t**2, 1.8 + 2.2*t))
    uv = camera.project_points(positions)
    states = ['LOCKED', 'LOCKED', 'COAST', 'LOCKED', 'LOCKED', 'LOCKED', 'SEARCHING', 'LOCKED']

    class SyntheticPixels:
        def process_frame(self, gray, dt):
            i = int(gray.item())
            return *uv[i], 8., states[i], None

    analyzer = LiveAnalyzer(camera, tracker=SyntheticPixels())
    results = [analyzer.process(Frame(i, 1_000_000_000+i*20_000_000, np.array(i))) for i in range(len(states))]
    assert results[0].uv is not None and results[0].landing_xz_m is None
    assert results[2].uv is None and results[2].observation_count == 2
    assert results[5].fit_status == 'SUCCESS' and results[5].observation_count == 5
    np.testing.assert_allclose(results[5].xyz_m, positions[5], atol=1e-5)
    assert results[5].landing_xz_m and results[5].forecast_ms > 0
    assert results[6].landing_xz_m is None and results[6].observation_count == 0
    assert results[7].landing_xz_m is None and results[7].observation_count == 1


def test_bounded_lane_preserves_written_frame_samples_and_monotonic_availability():
    started, release = Event(), Event()
    processed = []

    class ControlledAnalyzer:
        def process(self, frame):
            if frame.index == 0:
                started.set()
                assert release.wait(2)
            assert not frame.gray.flags.writeable
            processed.append((frame.index, frame.gray.item()))
            return Result(frame, 'SEARCHING', 'NO_NEW_OBSERVATION', 0)

    lane = LatestFrameLane(ControlledAnalyzer(), max_recorded=4)
    capture_copy = []
    try:
        def submit(i):
            pixels = np.array(i)
            pixels.setflags(write=False)
            capture_copy.append(pixels.copy().item())
            assert lane.submit(Frame(i, monotonic_ns(), pixels))

        submit(0)
        assert started.wait(2)
        for i in (1, 2, 3):
            submit(i)
    finally:
        release.set()
        assert lane.close()
    assert lane.error is None
    assert capture_copy == [0, 1, 2, 3]
    assert processed == [(0, 0), (3, 3)]
    assert (lane.submitted, lane.processed, lane.replaced) == (4, 2, 2)
    assert [r[0] for r in lane.records()] == [0, 3]
    assert all(capture <= available for _, capture, available, *_ in lane.records())
    assert lane.latest().frame.index == 3
    assert not lane.submit(Frame(4, monotonic_ns(), np.array(4)))


def test_analysis_error_stops_lane_without_raising_to_capture():
    class BrokenAnalyzer:
        def process(self, frame):
            raise RuntimeError('Analysis stopped')

    lane = LatestFrameLane(BrokenAnalyzer(), max_recorded=4)
    assert lane.submit(Frame(0, monotonic_ns(), np.array(0)))
    assert lane.close()
    assert lane.error == 'RuntimeError: Analysis stopped'
    assert not lane.submit(Frame(1, monotonic_ns(), np.array(1)))
    assert lane.latest() is None and lane.records() == ()


def test_archived_trial_23_native_analyzer_smoke():
    trial = ROOT / '现场记录/采集记录/23_试抛03'
    frames_file = trial / '灰度原帧.npy'
    if not frames_file.is_file():
        pytest.skip('Local archival footage is not distributed')
    frames = np.load(frames_file, mmap_mode='r')
    assert not frames.flags.writeable
    with (trial / '时间戳.csv').open() as stream:
        times = [int(row['monotonic_ns']) for row in csv.DictReader(stream)]
    camera = camera_from_snapshot(json.loads((trial / 'camera_calib.json').read_text()))
    analyzer = LiveAnalyzer(camera)
    results = [analyzer.process(Frame(i, times[i], frames[i])) for i in range(250)]
    assert results[190].uv and not results[190].landing_xz_m
    result = results[249]
    assert result.fit_status == 'SUCCESS'
    assert result.frame.index == 249 and result.uv and result.xyz_m and result.landing_xz_m
    # No human flight bounds in the preview prototype. This is intentionally not the replay score.
    assert 50 < result.forecast_ms < 170
    print(f'ARCHIVE F249 uv={result.uv} xyz_m={result.xyz_m} landing_xz_m={result.landing_xz_m} '
          f'forecast_ms={result.forecast_ms:.2f} n={result.observation_count}')
