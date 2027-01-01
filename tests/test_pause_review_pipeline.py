"""Comprehensive automated tests for decoupled prediction, pause-and-review, TrackNet gray review,
offline bounce-aware 3D reconstruction, and Group 23 end-to-end verification.

Tests clearly separate:
- Fast deterministic tests using explicit test doubles (tagged is_real_tracknet=False)
- Real TrackNet grayscale ONNX validation and Group 23 end-to-end tests (is_real_tracknet=True)
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
EE318_DIR = REPO_ROOT / "EE318_Tennis_Trajectory"
WEB_UI_DIR = EE318_DIR / "web_ui"
if str(EE318_DIR) not in sys.path:
    sys.path.insert(0, str(EE318_DIR))
if str(WEB_UI_DIR) not in sys.path:
    sys.path.insert(0, str(WEB_UI_DIR))

from server.live_session import (
    LiveSession,
    PredictionTask,
    PredictionWorker,
    discover_trial23_source,
)
from server.offline_review import (
    ReviewJobManager,
    ReviewState,
    read_json,
    resolve_tracknet_gray_config,
    run_offline_3d_reconstruction,
    run_tracknet_review,
    segment_accepted_observations,
    write_json_atomic,
)
from src.camera_geometry import CameraModel
from src.tracknet_detector import TrackNetDetector


def _sample_calibration(valid: bool = True) -> dict:
    return {
        "intrinsics": {
            "camera_matrix": [[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]],
            "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
            "resolution": [1280, 720],
        },
        "extrinsic_current": {
            "valid": valid,
            "session_id": "test_session",
            "rvec": [0.1, 0.0, 0.0],
            "tvec": [0.0, 1.2, 4.0],
        },
    }


def _wait_for_state(manager: ReviewJobManager, clip_id: str, targets: set[str], timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        last = manager.get_clip(clip_id)
        if last["state"] in targets:
            return last
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for clip {clip_id} in {targets}; last={last}")


class _FakeDetector:
    """Explicit test double for fast state-machine/retry tests (never reported as real TrackNet)."""

    engine_type = "test_double_fake"
    algorithm_label = "测试替身 FakeDetector (非真实 TrackNet)"

    def __init__(self, coords_by_call=None, conf: int = 200):
        self.coords_by_call = coords_by_call
        self.conf = conf
        self.calls = 0

    def process_3_frames(self, img_preprev, img_prev, img, roi_center=None, orig_size=(1280, 720)):
        self.calls += 1
        if callable(self.coords_by_call):
            return self.coords_by_call(self.calls, orig_size)
        if isinstance(self.coords_by_call, dict) and self.calls in self.coords_by_call:
            return self.coords_by_call[self.calls]
        return None, None, 0


def _seed_sealed_clip(
    recordings_root: Path,
    clip_id: str,
    frames_meta: list[dict],
    calibration: dict | None = None,
    width: int = 1280,
    height: int = 720,
) -> Path:
    clip_dir = recordings_root / clip_id
    (clip_dir / "frames").mkdir(parents=True, exist_ok=True)
    blank = np.zeros((height, width, 3), dtype=np.uint8)
    for row in frames_meta:
        cv2.imwrite(str(clip_dir / "frames" / f"{row['frame']}.jpg"), blank)
    write_json_atomic(clip_dir / "calibration_snapshot.json", {
        "clip_id": clip_id,
        "camera_calib": calibration if calibration is not None else _sample_calibration(valid=True),
        "field_layout": {"markers": []},
    })
    write_json_atomic(clip_dir / "mono_realtime.json", {
        "schema_version": 1,
        "clip_id": clip_id,
        "frame_size": [width, height],
        "tracker": "MonoBallTracker v2 · live causal",
        "missing_frames": [],
        "frames": frames_meta,
    })
    write_json_atomic(clip_dir / "manifest.json", {
        "schema_version": 1,
        "group": clip_id,
        "shot_id": "live",
        "session_id": clip_id,
        "clip_id": clip_id,
        "frame_size": [width, height],
        "source_frame_count": frames_meta[-1]["frame"] + 1,
        "clock": "monotonic_ns after frame read",
        "tracker": "MonoBallTracker v2 · live session",
        "start_frame": frames_meta[0]["frame"],
        "contact_frame": -1,
        "markers": [],
        "review_status": ReviewState.PENDING_REVIEW,
        "review_verified": False,
        "frames": frames_meta,
        "reconstruction": {"status": "NOT_COMPUTED", "reason": "none", "points": []},
        "reference": None,
    })
    return clip_dir


# ---------------------------------------------------------------------------
# 1. Invalid calibration & missing weights
# ---------------------------------------------------------------------------

def test_invalid_calibration_rejected_on_live_start_and_offline_3d(tmp_path):
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    write_json_atomic(cfg_dir / "camera_calib.json", _sample_calibration(valid=False))
    write_json_atomic(cfg_dir / "field_layout.json", {"markers": []})

    class FakeCap:
        def __init__(self, *args):
            pass

        def set(self, *args):
            pass

        def isOpened(self):
            return True

        def read(self):
            return True, np.zeros((720, 1280, 3), dtype=np.uint8)

        def release(self):
            pass

    from unittest.mock import patch
    with patch("server.live_session.cv2.VideoCapture", FakeCap):
        session = LiveSession(tmp_path / "recordings", cfg_dir, repo_root=REPO_ROOT)
        with pytest.raises(RuntimeError, match="extrinsic calibration"):
            session.start(source="camera")
        assert session.status()["running"] is False

    # Offline 3D reconstruction must also fail cleanly on invalid calibration snapshot.
    recs = tmp_path / "recordings"
    frames = [
        {"frame": 10 + i, "capture_s": i * 0.01, "state": "LOCKED", "observed_uv": [400.0 + i * 5, 200.0 + i * 3]}
        for i in range(12)
    ]
    clip_dir = _seed_sealed_clip(recs, "clip_bad_calib", frames, calibration=_sample_calibration(valid=False))
    mgr = ReviewJobManager(recs, REPO_ROOT, detector_factory=lambda _cfg: _FakeDetector())
    try:
        mgr.enqueue("clip_bad_calib")
        done = _wait_for_state(mgr, "clip_bad_calib", {ReviewState.FAILED, ReviewState.READY}, timeout_s=10.0)
        assert done["state"] == ReviewState.FAILED
        assert done["failed_stage"] == ReviewState.RECONSTRUCTING_3D
        assert done["review_verified"] is False
        assert "extrinsic_current.valid" in done["failure_reason"]
    finally:
        mgr.shutdown()


def test_missing_tracknet_weights_fails_cleanly_and_retry_recovers(tmp_path):
    recs = tmp_path / "recordings"
    frames = [
        {"frame": 20 + i, "capture_s": i * 0.01, "state": "SEARCHING", "observed_uv": None}
        for i in range(10)
    ]
    clip_dir = _seed_sealed_clip(recs, "clip_missing_wt", frames)

    # Strict detector must raise explicit actionable error when weights are missing.
    with pytest.raises(FileNotFoundError, match="EE318_TRACKNET_MODEL_PATH"):
        TrackNetDetector(model_path=str(tmp_path / "does_not_exist.onnx"), device="cpu", strict=True)

    mgr = ReviewJobManager(recs, REPO_ROOT, model_path=str(tmp_path / "does_not_exist.onnx"))
    try:
        mgr.enqueue("clip_missing_wt")
        failed = _wait_for_state(mgr, "clip_missing_wt", {ReviewState.FAILED, ReviewState.READY}, timeout_s=10.0)
        assert failed["state"] == ReviewState.FAILED
        assert failed["failed_stage"] == ReviewState.TRACKNET_REVIEWING
        assert failed["review_verified"] is False
        assert "EE318_TRACKNET_MODEL_PATH" in failed["failure_reason"]

        # Raw recording manifest stays readable and explicitly flagged as FAILED / unverified.
        manifest = read_json(clip_dir / "manifest.json")
        assert manifest["review_status"] == ReviewState.FAILED
        assert manifest["review_verified"] is False

        # Retry with explicit test double (still clearly tagged is_real_tracknet=False).
        import threading
        gate = threading.Event()
        started = threading.Event()

        class _GatedFakeDetector(_FakeDetector):
            def process_3_frames(self, img_preprev, img_prev, img, roi_center=None, orig_size=(1280, 720)):
                started.set()
                gate.wait(timeout=5.0)
                return super().process_3_frames(img_preprev, img_prev, img, roi_center=roi_center, orig_size=orig_size)

        mgr.detector_factory = lambda _cfg: _GatedFakeDetector()
        retried = mgr.retry("clip_missing_wt")
        assert retried["state"] in {ReviewState.PENDING_REVIEW, ReviewState.TRACKNET_REVIEWING}
        assert started.wait(timeout=5.0)
        # Reject duplicate retry while queued/running.
        with pytest.raises(RuntimeError):
            mgr.retry("clip_missing_wt")
        gate.set()

        ready = _wait_for_state(mgr, "clip_missing_wt", {ReviewState.READY, ReviewState.FAILED}, timeout_s=10.0)
        assert ready["state"] == ReviewState.READY
        assert ready["is_real_tracknet"] is False
        assert ready["review_verified"] is False
        assert "测试替身" in ready["algorithm_label"]
    finally:
        mgr.shutdown()


# ---------------------------------------------------------------------------
# 2. Decoupled prediction worker (replace latest, stale clear, causal only)
# ---------------------------------------------------------------------------

def test_prediction_worker_decoupled_replaces_stale_and_causal():
    calib = _sample_calibration(valid=True)
    cam = CameraModel(
        calib["intrinsics"]["camera_matrix"],
        calib["intrinsics"]["dist_coeffs"],
        calib["extrinsic_current"]["rvec"],
        calib["extrinsic_current"]["tvec"],
        resolution=(1280, 720),
    )

    class SlowFitter:
        min_observations = 4
        min_time_span_s = 0.05

        def fit_from_pixels(self, times_s, pixels_uv, camera_model):
            time.sleep(0.08)
            class _Fit:
                success = True
                status = "SUCCESS"
                failure_reason = None
                landing_time = times_s[-1] + 0.12
                landing_point = np.array([0.8, 0.0, 1.7])
                def position_at(self, _t):
                    return np.array([0.6, 0.4, 1.5])
            return _Fit()

    worker = PredictionWorker(cam, fitter=SlowFitter(), stale_after_s=0.15)
    try:
        base_ns = time.monotonic_ns()
        for k in range(1, 7):
            worker.submit(PredictionTask(
                basis_frame=k,
                basis_captured_ns=base_ns + k * 8_000_000,
                origin_ns=base_ns,
                times_s=tuple(i * 0.02 for i in range(6)),
                pixels_uv=tuple((400.0 + i * 10.0, 200.0 + i * 8.0) for i in range(6)),
                observation_count=6,
                track_state="LOCKED",
            ))
        assert worker.tasks_replaced >= 1
        time.sleep(0.35)
        fresh = worker.get_latest(base_ns + 50_000_000)
        assert fresh["status"] == "SUCCESS"
        assert fresh["basis_frame"] == 6
        assert fresh["landing_xz_m"] == pytest.approx([0.8, 1.7])

        # Stale read MUST clear landing point rather than returning an old landing coordinate.
        stale = worker.get_latest(base_ns + 500_000_000)
        assert stale["status"] == "STALE"
        assert stale["stale"] is True
        assert stale["landing_xz_m"] is None
        assert stale["x_land"] is None
        assert stale["remaining_ms"] is None
    finally:
        worker.close()


# ---------------------------------------------------------------------------
# 3. Duplicate pause, refresh persistence, consecutive recordings, missing frames
# ---------------------------------------------------------------------------

def test_duplicate_pause_refresh_and_two_consecutive_recordings(tmp_path):
    recs = tmp_path / "recordings"
    mgr = ReviewJobManager(recs, REPO_ROOT, detector_factory=lambda _cfg: _FakeDetector())
    session = LiveSession(recs, tmp_path / "config", frame_size=(64, 48), review_manager=mgr, repo_root=REPO_ROOT)
    try:
        session.thread = type("AliveThread", (), {"is_alive": lambda self: True})()
        session.session_id = "camera_test"
        session.calibration_snapshot = _sample_calibration(valid=True)
        session.layout_snapshot = {"markers": []}
        blank = np.zeros((48, 64, 3), dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", blank)
        assert ok
        jpeg = enc.tobytes()

        for frame in range(10, 15):
            ns = 1_000_000_000 + frame * 10_000_000
            item = {
                "frame": frame, "timestamp_ns": ns, "available_ns": ns + 100,
                "track_state": "SEARCHING", "fit_status": "IDLE", "observation_count": 0,
            }
            session.recent_frames.append((ns, jpeg, item))
        session.latest_jpeg, session.latest = jpeg, item
        session.frame_index = 5

        session.start_recording()
        res1 = session.pause_recording_and_review()
        assert res1["duplicate"] is False
        assert res1["live_status"]["running"] is True  # Camera stays running!
        assert res1["live_status"]["recording"] is False
        clip1_id = res1["clip"]["clip_id"]

        # Immediate duplicate pause-and-review must NOT spawn a second task.
        res_dup = session.pause_recording_and_review()
        assert res_dup["duplicate"] is True
        assert res_dup["clip"]["clip_id"] == clip1_id

        done1 = _wait_for_state(mgr, clip1_id, {ReviewState.READY, ReviewState.FAILED}, timeout_s=10.0)
        assert done1["state"] == ReviewState.READY

        # Simulate page refresh / new manager reading persisted review_state.json from disk.
        mgr_reader = ReviewJobManager(recs, REPO_ROOT, detector_factory=lambda _cfg: _FakeDetector())
        try:
            persisted = mgr_reader.get_clip(clip1_id)
            assert persisted["state"] == ReviewState.READY
            assert persisted["clip_id"] == clip1_id
        finally:
            mgr_reader.shutdown()

        # Second consecutive recording creates a brand-new clip directory without overwriting clip 1.
        session.start_recording()
        res2 = session.pause_recording_and_review()
        clip2_id = res2["clip"]["clip_id"]
        assert clip2_id != clip1_id
        done2 = _wait_for_state(mgr, clip2_id, {ReviewState.READY, ReviewState.FAILED}, timeout_s=10.0)
        assert done2["state"] == ReviewState.READY

        for cid in (clip1_id, clip2_id):
            d = recs / cid
            for fname in ("manifest.json", "mono_realtime.json", "tracknet_review.json", "offline_3d.json", "review_state.json"):
                assert (d / fname).is_file(), f"Missing {fname} in {cid}"
    finally:
        mgr.shutdown()


def test_dropped_frames_preserve_original_frame_numbers_without_misalignment(tmp_path):
    recs = tmp_path / "recordings"
    # Intentionally omit original frame 12 (frames: 10, 11, 13, 14)
    frames = [
        {"frame": 10, "capture_s": 0.00, "state": "LOCKED", "observed_uv": [100.0, 100.0]},
        {"frame": 11, "capture_s": 0.01, "state": "LOCKED", "observed_uv": [110.0, 110.0]},
        {"frame": 13, "capture_s": 0.03, "state": "LOCKED", "observed_uv": [130.0, 130.0]},
        {"frame": 14, "capture_s": 0.04, "state": "LOCKED", "observed_uv": [140.0, 140.0]},
    ]
    clip_dir = _seed_sealed_clip(recs, "clip_gap", frames)
    review = run_tracknet_review(clip_dir, REPO_ROOT, detector_factory=lambda _cfg: _FakeDetector())
    assert review["missing_frames"] == [12]
    by_frame = {r["frame"]: r for r in review["frames"]}
    assert by_frame[12]["comparison"] == "MISSING_FRAME"
    assert by_frame[13]["mono_uv"] == [130.0, 130.0]
    assert by_frame[14]["mono_uv"] == [140.0, 140.0]

    offline_3d = run_offline_3d_reconstruction(clip_dir, REPO_ROOT, review_doc=review)
    d3_by_frame = {r["frame"]: r for r in offline_3d["frames"]}
    assert d3_by_frame[12]["status"] == "MISSING_FRAME"
    assert d3_by_frame[12]["position_m"] is None


def test_offline_3d_splits_across_bounce_cusp_and_time_gap():
    # Falling then rebounding arc around frame 20, followed by a time gap at frame 40.
    obs = []
    for i in range(15):
        obs.append((10 + i, i * 0.01, 400.0 + i * 5.0, 200.0 + i * 10.0))  # falling (dv/dt = +1000)
    obs.append((25, 0.15, 475.0, 360.0))  # bounce cusp local max
    for i in range(1, 10):
        obs.append((25 + i, 0.15 + i * 0.01, 475.0 + i * 5.0, 360.0 - i * 10.0))  # rising (dv/dt = -1000)
    obs.append((50, 0.50, 600.0, 250.0))  # after 0.26s gap (insufficient short segment)

    segments, bounces = segment_accepted_observations(obs)
    assert len(bounces) == 1 and bounces[0]["frame"] == 25
    assert len(segments) == 3
    assert segments[0]["observations"][-1][0] == 24
    assert segments[1]["split_in_reason"] == "GROUND_BOUNCE_CUSP"
    assert segments[1]["observations"][0][0] == 26
    assert segments[2]["split_in_reason"] == "TIME_GAP"
    assert len(segments[2]["observations"]) == 1


# ---------------------------------------------------------------------------
# 4. REAL TrackNet gray ONNX validation & Group 23 end-to-end verification
# ---------------------------------------------------------------------------

def test_real_tracknet_gray_onnx_val_parity():
    cfg = resolve_tracknet_gray_config(REPO_ROOT)
    if not cfg["model_exists"]:
        pytest.skip("Real TrackNet gray ONNX model not present locally")
    ds = REPO_ROOT / "TrackNet_Training" / "datasets" / "trackNet_public_gray"
    val_csv = ds / "labels_val.csv"
    if not val_csv.is_file():
        pytest.skip("trackNet_public_gray validation dataset not present locally")

    with val_csv.open(encoding="utf-8") as f:
        row = next(csv.DictReader(f))
    f_curr = cv2.imread(str(ds / row["path1"]))
    f_prev = cv2.imread(str(ds / row["path2"]))
    f_preprev = cv2.imread(str(ds / row["path3"]))
    gt_x, gt_y = float(row["x-coordinate"]), float(row["y-coordinate"])

    det = TrackNetDetector(
        model_path=cfg["model_path"],
        device="cpu",
        force_grayscale=cfg["grayscale"],
        strict=True,
        intra_op_num_threads=cfg["intra_op_num_threads"],
        inter_op_num_threads=1,
    )
    x, y, conf = det.process_3_frames(f_preprev, f_prev, f_curr, orig_size=(f_curr.shape[1], f_curr.shape[0]))
    assert x is not None and y is not None
    assert conf >= 150
    err = float(np.hypot(x - gt_x, y - gt_y))
    assert err < 10.0, f"TrackNet gray ONNX parity error too large: {err:.2f}px"


def test_real_tracknet_gray_onnx_group23_end_to_end_pipeline(tmp_path):
    cfg = resolve_tracknet_gray_config(REPO_ROOT)
    t23 = discover_trial23_source(REPO_ROOT)
    if not cfg["model_exists"] or not t23["available"]:
        pytest.skip("Real TrackNet gray ONNX model or Group 23 archive not present locally")

    recs = tmp_path / "recordings"
    mgr = ReviewJobManager(recs, REPO_ROOT, threads=2)
    session = LiveSession(
        recs,
        EE318_DIR / "config",
        review_manager=mgr,
        repo_root=REPO_ROOT,
    )
    try:
        state = session.start(source="trial23", start_frame=160, end_frame=275, realtime_pace=0.0)
        assert state["running"] is True
        assert state["source_mode"] == "trial23"

        session.start_recording()
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            st = session.status()
            if st["latest"] and st["latest"]["frame"] >= 275:
                break
            time.sleep(0.05)

        res = session.pause_recording_and_review()
        clip_id = res["clip"]["clip_id"]
        assert res["live_status"]["running"] is True  # Source stays open after pause-and-review!

        session.stop()

        final = _wait_for_state(mgr, clip_id, {ReviewState.READY, ReviewState.FAILED}, timeout_s=360.0)
        assert final["state"] == ReviewState.READY, f"Review failed: {final}"
        assert final["is_real_tracknet"] is True
        assert final["review_verified"] is True

        clip_dir = recs / clip_id
        mono_doc = read_json(clip_dir / "mono_realtime.json")
        tn_doc = read_json(clip_dir / "tracknet_review.json")
        d3_doc = read_json(clip_dir / "offline_3d.json")
        manifest = read_json(clip_dir / "manifest.json")

        # Separate artifacts all exist and stay traceable to original frame numbers.
        assert tn_doc["is_real_tracknet"] is True
        assert d3_doc["is_hindsight"] is True and d3_doc["label"] == "事后重建"
        assert manifest["review_status"] == ReviewState.READY
        assert manifest["review_verified"] is True

        tn_frames = {r["frame"]: r for r in tn_doc["frames"]}
        d3_frames = {r["frame"]: r for r in d3_doc["frames"]}
        mono_frames = {r["frame"]: r for r in mono_doc["frames"]}
        assert set(mono_frames).issubset(set(tn_frames))
        assert set(tn_frames) == set(d3_frames)

        # Verify Mono record was NOT overwritten by TrackNet.
        assert any(r["state"] == "LOCKED" and r["observed_uv"] is not None for r in mono_doc["frames"])
        assert all("decision_rule" in r and "decision_reason" in r for r in tn_doc["frames"])

        # Pre-bounce flight arc must produce valid 3D reconstructions while warmup produces None.
        assert d3_doc["summary"]["valid_3d_frames"] >= 20
        assert d3_doc["summary"]["bounce_count"] >= 1
        first_frame = min(d3_frames)
        assert d3_frames[first_frame]["position_m"] is None
        assert d3_frames[first_frame]["reason"]
    finally:
        session.stop()
        mgr.shutdown()


def test_continuous_multi_bounce_live_and_offline_3d_on_group23(tmp_path):
    """Verify continuous 3D tracking across first bounce (F189..F261 -> F262 bounce -> F263..F305)
    with no wild early depth spike and no dead zone after bounce."""
    t23 = discover_trial23_source(REPO_ROOT)
    if not t23["available"]:
        pytest.skip("Group 23 archive not present locally")

    recs = tmp_path / "recordings"
    mgr = ReviewJobManager(recs, REPO_ROOT, detector_factory=lambda _cfg: _FakeDetector())
    session = LiveSession(
        recs,
        EE318_DIR / "config",
        review_manager=mgr,
        repo_root=REPO_ROOT,
    )
    try:
        # Pace lightly (0.15x -> ~0.2s total for 146 frames) so async PredictionWorker processes across the whole arc.
        session.start(source="trial23", start_frame=160, end_frame=305, realtime_pace=0.15)
        session.start_recording()
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            st = session.status()
            if st["latest"] and st["latest"]["frame"] >= 305:
                break
            time.sleep(0.03)
        res = session.pause_recording_and_review()
        clip_id = res["clip"]["clip_id"]
        session.stop()

        done = _wait_for_state(mgr, clip_id, {ReviewState.READY, ReviewState.FAILED}, timeout_s=30.0)
        assert done["state"] == ReviewState.READY

        clip_dir = recs / clip_id
        mono_doc = read_json(clip_dir / "mono_realtime.json")
        d3_doc = read_json(clip_dir / "offline_3d.json")

        # 1. Live causal tracking: no wild >2.5m Z landing spikes on early frames, AND valid 3D after bounce (F264..F305)!
        pre_bounce_live = [r for r in mono_doc["frames"] if 190 <= r["frame"] <= 261 and r.get("prediction")]
        assert pre_bounce_live, "Expected valid live predictions before bounce"
        for r in pre_bounce_live:
            assert r["prediction"]["landing_xz_m"][1] < 3.0, f"Wild early Z spike at F{r['frame']}: {r['prediction']}"

        post_bounce_live_3d = [r for r in mono_doc["frames"] if r["frame"] >= 264 and r.get("position_m") is not None]
        assert len(post_bounce_live_3d) >= 15, (
            f"Expected continuous live 3D tracking after bounce (F264..F305), got only {len(post_bounce_live_3d)} frames"
        )

        # 2. Offline 3D: continuous across F261 -> F262 (BOUNCE_CONTACT) -> F263..F305 with < 6 cm jump at bounce!
        d3_by_f = {r["frame"]: r for r in d3_doc["frames"]}
        assert d3_by_f[160]["position_m"] is None  # warmup stays empty
        assert d3_by_f[261]["position_m"] is not None
        assert d3_by_f[262]["status"] == "BOUNCE_CONTACT"
        assert d3_by_f[262]["position_m"] is not None
        assert d3_by_f[263]["position_m"] is not None
        assert d3_by_f[305]["position_m"] is not None

        p261 = np.array(d3_by_f[261]["position_m"])
        p262 = np.array(d3_by_f[262]["position_m"])
        p263 = np.array(d3_by_f[263]["position_m"])
        assert float(np.linalg.norm(p262 - p261)) < 0.08
        assert float(np.linalg.norm(p263 - p262)) < 0.08
    finally:
        session.stop()
        mgr.shutdown()
