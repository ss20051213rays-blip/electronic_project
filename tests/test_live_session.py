import csv
import json

import cv2
import numpy as np
import pytest

from EE318_Tennis_Trajectory.web_ui.server.live_session import LiveSession


def test_live_session_fails_without_camera(monkeypatch, tmp_path):
    class ClosedCapture:
        def __init__(self, *args):
            pass
        def set(self, *args):
            pass
        def isOpened(self):
            return False
        def release(self):
            pass

    monkeypatch.setattr("EE318_Tennis_Trajectory.web_ui.server.live_session.cv2.VideoCapture", ClosedCapture)
    session = LiveSession(tmp_path / "recordings", tmp_path / "config")
    with pytest.raises(RuntimeError, match="Cannot open camera"):
        session.start()
    assert session.status()["running"] is False
    assert session.status()["recording"] is False
    assert "Cannot open camera" in session.status()["error"]


def test_record_manifest_contains_no_fake_reference(tmp_path):
    session = LiveSession(tmp_path / "recordings", tmp_path / "config")
    session.output_root.mkdir(parents=True)
    session.session_dir = session.output_root / "session_test"
    session.session_dir.mkdir()
    session.thread = type("AliveThread", (), {"is_alive": lambda self: True})()
    session.recorded_frames = [{
        "frame": 3, "capture_ns": 20_000_000, "segment": "live", "state": "LOCKED",
        "observed_uv": [100.0, 200.0], "observation_count": 4,
        "fit_status": "INSUFFICIENT_OBSERVATIONS", "fit_reason": None,
        "position_m": None, "prediction": None,
    }]
    status = session.stop_recording()
    assert status["replay_url"].endswith("manifest.json")
    manifest = json.loads((session.session_dir / "manifest.json").read_text())
    assert manifest["frames"][0]["observed_uv"] == [100.0, 200.0]
    assert manifest["reference"] is None
    assert manifest["frames"][0]["position_m"] is None


def test_replay_rows_keep_monotonic_relative_capture_times(tmp_path):
    session = LiveSession(tmp_path / "recordings", tmp_path / "config")
    session.output_root.mkdir(parents=True)
    session.session_dir = session.output_root / "session_clock"
    session.session_dir.mkdir()
    session.marker_layout = []
    session.recorded_frames = [
        {"frame": 20, "capture_ns": 9_000_000_000_000_000_000, "state": "LOCKED", "observed_uv": [10.0, 20.0],
         "observation_count": 3, "fit_status": "INSUFFICIENT_OBSERVATIONS", "position_m": None, "prediction": None},
        {"frame": 21, "capture_ns": 9_000_000_000_000_000_001, "state": "LOCKED", "observed_uv": [11.0, 21.0],
         "observation_count": 4, "fit_status": "OK", "position_m": [.1, .2, .3], "prediction": None},
    ]
    session.thread = type("AliveThread", (), {"is_alive": lambda self: True})()
    session.stop_recording()
    manifest = json.loads((session.session_dir / "manifest.json").read_text())
    rows = manifest["frames"]
    assert rows[0]["capture_s"] == 0
    assert rows[1]["capture_s"] == 1e-9
    assert rows[1]["frame"] == rows[0]["frame"] + 1
    assert session.stop_recording()["replay_url"]


def test_recordings_share_pre_roll_frames_without_overwriting(tmp_path):
    session = LiveSession(tmp_path / "recordings", tmp_path / "config", frame_size=(64, 48))
    session.thread = type("AliveThread", (), {"is_alive": lambda self: True})()
    session.session_id = "camera_test"
    pixels = np.zeros((48, 64, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", pixels)
    assert ok
    jpeg = encoded.tobytes()
    for frame in range(3):
        ns = 1_000_000_000 * (frame + 1) + frame
        item = {"frame": frame, "timestamp_ns": ns, "available_ns": ns + 100,
                "track_state": "LOCKED", "fit_status": "INSUFFICIENT_OBSERVATIONS", "observation_count": frame}
        session.recent_frames.append((ns, jpeg, item))
    session.latest_jpeg, session.latest = jpeg, item
    session.frame_index = 3

    first = session.start_recording()
    assert first["recording"] and first["session_id"] == "camera_test"
    assert session.preview(first["session_id"], -1) == (jpeg, item)
    assert session.preview(first["session_id"], 2) is None
    with pytest.raises(RuntimeError, match="Start a real camera session"):
        session.preview("other_session", -1)
    first = session.stop_recording()
    first_dir = session.session_dir
    rows = json.loads((first_dir / "manifest.json").read_text())["frames"]
    assert [row["frame"] for row in rows] == [1, 2]
    assert rows[1]["capture_s"] == pytest.approx(1.000000001)
    assert (first_dir / "frames" / "2.jpg").read_bytes() == jpeg
    with (first_dir / "telemetry.csv").open() as source:
        assert [int(row["frame"]) for row in csv.DictReader(source)] == [1, 2]
    movie = cv2.VideoCapture(str(first_dir / "capture.mp4"))
    try:
        assert movie.read()[0]
    finally:
        movie.release()
    session.start_recording()
    second = session.stop_recording()
    assert first["replay_url"] != second["replay_url"]
    assert (first_dir / "manifest.json").is_file()
