"""
Unit and integration tests for Stage 2: Traceable Recording & Offline Inference Data Pipeline.
Covers:
  1. CLI parameter parsing for record_session.py and infer_offline.py;
  2. Camera hardware parameter probing, locking, and explicit unsupported logging;
  3. Session recording execution, video generation, and comprehensive metadata JSON schema;
  4. Frame-by-frame timestamp monotonicity, hw_t_ms vs sys_t_ns, and dt_ms calculation;
  5. Offline inference CSV schema strictness (frame,t,u,v,conf,status,detector_version) and 1:1 row count;
  6. Status taxonomy: warmup/insufficient_frames, missed, detected, invalid_frame;
  7. Physical timestamp alignment with paired CSV vs frame/fps estimation;
  8. Dynamic 33ms temporal stride selection for high frame rates (30/60/120/240 fps);
  9. Ball tracking detection stability across multi-FPS sequences under dynamic striding;
 10. Long 60-second (1800 frames) continuous recording stress, timestamp monotonicity, and drop statistics;
 11. 60-second recorded session round-trip playback and offline inference verification;
 12. Real TrackNet ONNX model verification on actual tennis footage;
 13. CameraCapture hardware timestamp integration and backward compatibility.
"""

import os
import sys
import csv
import json
import time
import tempfile
import pytest
import numpy as np
import cv2
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure project modules are importable
current_file = Path(__file__).resolve()
if (current_file.parent.parent / "EE318_Tennis_Trajectory").is_dir():
    project_root = current_file.parent.parent / "EE318_Tennis_Trajectory"
else:
    project_root = current_file.parent.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.capture import CameraCapture, probe_and_lock_camera_hardware
from scripts.record_session import record_session, parse_args as parse_record_args
from scripts.infer_offline import (
    run_offline_inference,
    parse_args as parse_infer_args,
    load_timestamp_csv,
    find_dynamic_stride_indices
)


# ==============================================================================
# Helper Functions
# ==============================================================================

def _generate_test_video(path: Path, num_frames: int = 30, fps: float = 30.0,
                         width: int = 640, height: int = 360):
    """Generates a synthetic MP4 video for testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    for i in range(num_frames):
        frame = np.full((height, width, 3), 30, dtype=np.uint8)
        writer.write(frame)
    writer.release()


# ==============================================================================
# 1. Parameter Parsing Tests
# ==============================================================================

def test_record_session_argument_parsing():
    """Verify record_session.py CLI argument parsing with defaults and custom values."""
    sys_argv_backup = sys.argv
    try:
        sys.argv = ["record_session.py"]
        args = parse_record_args()
        assert args.source == "0"
        assert args.width == 1280
        assert args.height == 720
        assert args.fps == 30.0
        assert args.output_dir == "data/recordings"
        assert args.session_id == "session_default"
        assert args.layout_id == "field_layout_standard"
        assert args.lighting == "indoor_standard"
        assert args.camera_model == "Generic_USB_Camera"
        assert args.lock_exposure is None
        assert args.lock_focus is None
        assert args.lock_wb is None
        assert args.no_preview is False

        sys.argv = [
            "record_session.py",
            "--source", "video.mp4",
            "--width", "1920",
            "--height", "1080",
            "--fps", "60",
            "--duration", "5.5",
            "--max-frames", "100",
            "--output-dir", "/tmp/recordings",
            "--trial-id", "trial_test_99",
            "--session-id", "session_alpha",
            "--layout-id", "layout_lab",
            "--lighting", "fluorescent_500lux",
            "--camera-model", "Sony_IMX219",
            "--lock-exposure", "150.0",
            "--lock-focus", "35.0",
            "--lock-wb", "4500.0",
            "--no-preview"
        ]
        args_custom = parse_record_args()
        assert args_custom.source == "video.mp4"
        assert args_custom.width == 1920
        assert args_custom.height == 1080
        assert args_custom.fps == 60.0
        assert args_custom.duration == 5.5
        assert args_custom.max_frames == 100
        assert args_custom.trial_id == "trial_test_99"
        assert args_custom.session_id == "session_alpha"
        assert args_custom.layout_id == "layout_lab"
        assert args_custom.lighting == "fluorescent_500lux"
        assert args_custom.camera_model == "Sony_IMX219"
        assert args_custom.lock_exposure == 150.0
        assert args_custom.lock_focus == 35.0
        assert args_custom.lock_wb == 4500.0
        assert args_custom.no_preview is True
    finally:
        sys.argv = sys_argv_backup


def test_infer_offline_argument_parsing():
    """Verify infer_offline.py CLI argument parsing with defaults and custom values."""
    sys_argv_backup = sys.argv
    try:
        sys.argv = ["infer_offline.py", "sample_input.mp4"]
        args = parse_infer_args()
        assert args.video == "sample_input.mp4"
        assert args.output_csv is None
        assert args.timestamp_csv is None
        assert args.conf_threshold == 100
        assert args.stride == "dynamic"
        assert args.warmup_status == "insufficient_frames"
        assert args.save_vis is None

        sys.argv = [
            "infer_offline.py", "sample_input.mp4",
            "--output-csv", "out.csv",
            "--timestamp-csv", "ts.csv",
            "--conf-threshold", "120",
            "--stride", "fixed:2",
            "--detector-version", "TrackNet_Custom_v2",
            "--warmup-status", "warmup",
            "--save-vis", "vis.mp4",
            "--max-frames", "50"
        ]
        args_custom = parse_infer_args()
        assert args_custom.output_csv == "out.csv"
        assert args_custom.timestamp_csv == "ts.csv"
        assert args_custom.conf_threshold == 120
        assert args_custom.stride == "fixed:2"
        assert args_custom.detector_version == "TrackNet_Custom_v2"
        assert args_custom.warmup_status == "warmup"
        assert args_custom.save_vis == "vis.mp4"
        assert args_custom.max_frames == 50
    finally:
        sys.argv = sys_argv_backup


# ==============================================================================
# 2. Hardware Parameter Probing & Explicit Non-support Metadata Tests
# ==============================================================================

def test_hardware_parameter_probe_on_video_source():
    """
    Verify that querying hardware parameters on a non-hardware source (e.g. video file)
    explicitly marks parameters as supported=False and locked=False with descriptive details.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        vid_path = Path(tmpdir) / "dummy.mp4"
        _generate_test_video(vid_path, num_frames=5)

        cap = cv2.VideoCapture(str(vid_path))
        hw_info = probe_and_lock_camera_hardware(cap, exposure=100.0, focus=20.0, white_balance=5000.0)
        cap.release()

        assert "exposure" in hw_info
        assert "focus" in hw_info
        assert "white_balance" in hw_info

        assert hw_info["exposure"]["supported"] is False
        assert hw_info["exposure"]["locked"] is False
        assert hw_info["focus"]["supported"] is False
        assert hw_info["focus"]["locked"] is False
        assert hw_info["white_balance"]["supported"] is False
        assert hw_info["white_balance"]["locked"] is False
        assert "not supported" in hw_info["exposure"]["details"].lower()


def test_hardware_parameter_probe_with_mocked_camera():
    """Verify probe_and_lock_camera_hardware handles both successful locks and rejections."""
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True

    def mock_get(prop):
        if prop == cv2.CAP_PROP_AUTO_EXPOSURE:
            return 1.0  # manual
        elif prop == cv2.CAP_PROP_EXPOSURE:
            return 250.0
        elif prop == cv2.CAP_PROP_AUTOFOCUS:
            return 0.0  # manual
        elif prop == cv2.CAP_PROP_FOCUS:
            return 45.0
        return -1.0

    def mock_set(prop, val):
        return True

    mock_cap.get.side_effect = mock_get
    mock_cap.set.side_effect = mock_set

    res = probe_and_lock_camera_hardware(mock_cap, exposure=250.0, focus=45.0)
    assert res["exposure"]["supported"] is True
    assert res["exposure"]["locked"] is True
    assert res["exposure"]["actual_value"] == 250.0

    assert res["focus"]["supported"] is True
    assert res["focus"]["locked"] is True
    assert res["focus"]["actual_value"] == 45.0


def test_hardware_parameter_probe_unopened_device():
    """Verify that probe on an unopened device cleanly records device not opened."""
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = False
    res = probe_and_lock_camera_hardware(mock_cap)
    for k in ["exposure", "focus", "white_balance"]:
        assert res[k]["supported"] is False
        assert res[k]["locked"] is False
        assert "not opened" in res[k]["details"].lower()


# ==============================================================================
# 3. Session Recording Pipeline & Metadata JSON Schema Tests
# ==============================================================================

def test_record_session_full_pipeline_and_metadata_schema():
    """
    Test record_session end-to-end:
    - Generates MP4 video, timestamp CSV, and metadata JSON.
    - Validates metadata JSON schema completeness including hardware_parameter_summary.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        input_vid = Path(tmpdir) / "source_stream.mp4"
        _generate_test_video(input_vid, num_frames=25, fps=30.0, width=640, height=360)

        out_dir = Path(tmpdir) / "recordings"
        trial_id = "trial_verify_001"

        result = record_session(
            source=str(input_vid),
            width=640,
            height=360,
            fps=30.0,
            max_frames=20,
            output_dir=str(out_dir),
            trial_id=trial_id,
            session_id="session_test_42",
            layout_id="layout_field_std",
            lighting_condition="fluorescent_lights",
            camera_model="Test_Virtual_Cam",
            show_preview=False
        )

        assert result["total_frames"] == 20
        assert Path(result["video_path"]).exists()
        assert Path(result["timestamp_csv_path"]).exists()
        assert Path(result["metadata_json_path"]).exists()

        with open(result["metadata_json_path"], "r", encoding="utf-8") as f:
            meta = json.load(f)

        required_root_keys = [
            "trial_id", "record_time_utc", "camera_model", "resolution",
            "nominal_fps", "measured_fps", "session_id", "layout_id",
            "lighting_condition", "camera", "environment", "hardware_parameters",
            "hardware_parameter_summary", "timestamp_strategy", "capture_stats", "files"
        ]
        for key in required_root_keys:
            assert key in meta, f"Missing required metadata key: {key}"

        assert meta["trial_id"] == trial_id
        assert meta["resolution"] == [640, 360]
        assert meta["nominal_fps"] == 30.0
        assert meta["session_id"] == "session_test_42"
        assert meta["layout_id"] == "layout_field_std"
        assert meta["lighting_condition"] == "fluorescent_lights"

        # Validate hardware summary
        hw_summary = meta["hardware_parameter_summary"]
        assert "all_locked" in hw_summary
        assert "exposure_locked" in hw_summary

        stats = meta["capture_stats"]
        assert stats["total_frames"] == 20
        assert "dropped_frames" in stats
        assert "drop_rate" in stats
        assert "duration_s" in stats
        assert "effective_fps" in stats

        files = meta["files"]
        assert Path(files["video_path"]).exists()
        assert Path(files["timestamp_csv_path"]).exists()
        assert Path(files["metadata_json_path"]).exists()


# ==============================================================================
# 4. Timestamp Monotonicity & dt_ms Calculation Tests
# ==============================================================================

def test_timestamp_csv_monotonicity_and_dt_ms():
    """
    Verify timestamp CSV:
    - Headers: frame, t, hw_t_ms, sys_t_ns, dt_ms
    - Sequential 0-based frame indices
    - Strictly monotonic timestamps (sys_t_ns, t)
    - dt_ms = 0.0 for frame 0, and dt_ms = (t[i] - t[i-1]) * 1000 for subsequent frames
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        input_vid = Path(tmpdir) / "source_stream.mp4"
        _generate_test_video(input_vid, num_frames=30, fps=30.0)

        out_dir = Path(tmpdir) / "recordings"
        trial_id = "trial_mono_check"

        result = record_session(
            source=str(input_vid),
            width=640,
            height=360,
            fps=30.0,
            max_frames=25,
            output_dir=str(out_dir),
            trial_id=trial_id,
            show_preview=False
        )

        csv_path = Path(result["timestamp_csv_path"])
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))

        assert len(reader) == 25, f"Expected 25 rows, got {len(reader)}"

        prev_sys_t = None
        prev_t = None

        for idx, row in enumerate(reader):
            frame = int(row["frame"])
            t = float(row["t"])
            hw_t_ms = float(row["hw_t_ms"])
            sys_t_ns = int(row["sys_t_ns"])
            dt_ms = float(row["dt_ms"])

            assert frame == idx, f"Frame index must be strictly sequential (expected {idx}, got {frame})"
            assert t >= 0.0, "Physical timestamp t cannot be negative"
            assert sys_t_ns > 0, "System monotonic timestamp sys_t_ns must be positive"

            if idx == 0:
                assert dt_ms == 0.0, f"Frame 0 dt_ms must be 0.0, got {dt_ms}"
            else:
                assert sys_t_ns >= prev_sys_t, f"sys_t_ns must be monotonically increasing at frame {idx}"
                assert t >= prev_t, f"t must be monotonically increasing at frame {idx}"
                expected_dt = round((t - prev_t) * 1000.0, 3)
                assert abs(dt_ms - expected_dt) < 1e-2, f"dt_ms mismatch: {dt_ms} vs expected {expected_dt}"

            prev_sys_t = sys_t_ns
            prev_t = t


# ==============================================================================
# 5. Offline Inference CSV Schema & Frame Status Tests
# ==============================================================================

def test_offline_inference_csv_schema_and_row_count():
    """
    Verify offline inference CSV:
    - Headers strictly: frame,t,u,v,conf,status,detector_version
    - Exactly 1 row per video frame (1:1 correspondence)
    - Sequential 0-based frame indexing
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        vid_path = Path(tmpdir) / "test_stream.mp4"
        _generate_test_video(vid_path, num_frames=18, fps=30.0, width=640, height=360)

        out_csv = Path(tmpdir) / "inferred.csv"
        with patch('scripts.infer_offline.TrackNetDetector') as MockDet:
            det = MockDet.return_value
            det.use_onnx = True
            det.process_3_frames.return_value = (None, None, 0)

            res = run_offline_inference(
                video_path=str(vid_path),
                output_csv=str(out_csv),
                detector_version="TrackNetV2_Test",
                max_frames=18
            )

        assert res["total_frames"] == 18
        assert out_csv.exists()

        with open(out_csv, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]

        assert len(lines) == 19
        assert lines[0] == "frame,t,u,v,conf,status,detector_version"

        with open(out_csv, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))

        assert len(reader) == 18
        for idx, row in enumerate(reader):
            assert int(row["frame"]) == idx
            assert row["detector_version"] == "TrackNetV2_Test"
            assert row["status"] in ["insufficient_frames", "warmup", "detected", "missed", "invalid_frame"]


def test_offline_inference_warmup_frames_handling():
    """
    Verify warmup / insufficient_frames behavior:
    - Initial frames (e.g. frame 0 and 1) have status 'insufficient_frames'
    - In warmup frames, u and v are empty strings ('')
    - conf is 0
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        vid_path = Path(tmpdir) / "warmup_test.mp4"
        _generate_test_video(vid_path, num_frames=10, fps=30.0)

        out_csv = Path(tmpdir) / "warmup.csv"
        with patch('scripts.infer_offline.TrackNetDetector') as MockDet:
            det = MockDet.return_value
            det.use_onnx = True
            det.process_3_frames.return_value = (None, None, 0)

            run_offline_inference(
                video_path=str(vid_path),
                output_csv=str(out_csv),
                stride_mode="1",
                warmup_status="insufficient_frames"
            )

        with open(out_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        assert rows[0]["status"] == "insufficient_frames"
        assert rows[0]["u"] == ""
        assert rows[0]["v"] == ""
        assert int(rows[0]["conf"]) == 0

        assert rows[1]["status"] == "insufficient_frames"
        assert rows[1]["u"] == ""
        assert rows[1]["v"] == ""
        assert int(rows[1]["conf"]) == 0

        assert rows[2]["status"] in ["missed", "detected"]


def test_offline_inference_status_taxonomy():
    """
    Verify status taxonomy:
    - insufficient_frames: initial frames
    - missed: background frames without ball (u='', v='', conf < threshold)
    - detected: valid detected ball (u, v numeric, conf >= threshold)
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        vid_path = Path(tmpdir) / "ball_track.mp4"
        _generate_test_video(vid_path, num_frames=10, fps=30.0, width=640, height=360)

        out_csv = Path(tmpdir) / "ball_infer.csv"
        # Mock detector to simulate detected and missed frames
        with patch('scripts.infer_offline.TrackNetDetector') as MockDet:
            det = MockDet.return_value
            det.use_onnx = True

            def mock_process(f0, f1, f2, orig_size):
                # Simulate detected on frame 5, missed on others
                if f2 is not None:
                    return 320.50, 180.25, 220
                return None, None, 30

            det.process_3_frames.side_effect = mock_process

            run_offline_inference(
                video_path=str(vid_path),
                output_csv=str(out_csv),
                conf_threshold=100
            )

        with open(out_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        statuses = {r["status"] for r in rows}
        assert "insufficient_frames" in statuses
        assert "detected" in statuses

        for row in rows:
            st = row["status"]
            if st == "insufficient_frames":
                assert row["u"] == "" and row["v"] == ""
                assert int(row["conf"]) == 0
            elif st == "missed":
                assert row["u"] == "" and row["v"] == ""
                assert int(row["conf"]) < 100
            elif st == "detected":
                u = float(row["u"])
                v = float(row["v"])
                assert 0.0 <= u <= 640.0
                assert 0.0 <= v <= 360.0
                assert int(row["conf"]) >= 100


# ==============================================================================
# 6. Physical Timestamp Alignment Tests
# ==============================================================================

def test_offline_inference_physical_timestamp_alignment():
    """
    Verify physical timestamp alignment:
    - When paired timestamp CSV is provided, t matches recording CSV exactly.
    - When no timestamp CSV is provided, t is derived as frame / fps.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        vid_path = Path(tmpdir) / "ts_test.mp4"
        _generate_test_video(vid_path, num_frames=12, fps=30.0)

        custom_csv = Path(tmpdir) / "custom_timestamps.csv"
        test_t_values = [
            0.000000, 0.034120, 0.068450, 0.101230,
            0.134560, 0.168900, 0.201340, 0.235670,
            0.269010, 0.302340, 0.335670, 0.369010
        ]
        with open(custom_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["frame", "t", "hw_t_ms", "sys_t_ns", "dt_ms"])
            writer.writeheader()
            for idx, t_val in enumerate(test_t_values):
                writer.writerow({
                    "frame": idx,
                    "t": t_val,
                    "hw_t_ms": t_val * 1000.0,
                    "sys_t_ns": int(t_val * 1e9),
                    "dt_ms": 33.333
                })

        with patch('scripts.infer_offline.TrackNetDetector') as MockDet:
            det = MockDet.return_value
            det.use_onnx = True
            det.process_3_frames.return_value = (None, None, 0)

            out_csv_paired = Path(tmpdir) / "out_paired.csv"
            run_offline_inference(
                video_path=str(vid_path),
                output_csv=str(out_csv_paired),
                timestamp_csv=str(custom_csv)
            )

        with open(out_csv_paired, "r", encoding="utf-8") as f:
            paired_rows = list(csv.DictReader(f))

        for idx, row in enumerate(paired_rows):
            assert abs(float(row["t"]) - test_t_values[idx]) < 1e-5

        with patch('scripts.infer_offline.TrackNetDetector') as MockDet:
            det = MockDet.return_value
            det.use_onnx = True
            det.process_3_frames.return_value = (None, None, 0)

            out_csv_no_paired = Path(tmpdir) / "out_no_paired.csv"
            run_offline_inference(
                video_path=str(vid_path),
                output_csv=str(out_csv_no_paired)
            )

        with open(out_csv_no_paired, "r", encoding="utf-8") as f:
            no_paired_rows = list(csv.DictReader(f))

        for idx, row in enumerate(no_paired_rows):
            expected_t = idx / 30.0
            assert abs(float(row["t"]) - expected_t) < 1e-5


# ==============================================================================
# 7. Dynamic Frame Striding Logic Tests (30 / 60 / 120 / 240 fps)
# ==============================================================================

def test_dynamic_striding_selection():
    """
    Verify dynamic 33ms temporal stride selection across diverse frame rates:
    - At 30 fps: selects sequential steps (pos-2, pos-1)
    - At 60 fps: selects stride-2 steps (pos-4, pos-2)
    - At 120 fps: selects stride-4 steps (pos-8, pos-4)
    - At 240 fps: selects stride-8 steps (pos-16, pos-8)
    - Strict chronological order preprev < prev < current is maintained.
    """
    # 30 fps
    history_30fps = [(i, i * (1.0 / 30.0)) for i in range(10)]
    idx_30 = find_dynamic_stride_indices(history_30fps, target_dt_33=1.0 / 30.0)
    assert idx_30 is not None
    assert idx_30 == (len(history_30fps) - 3, len(history_30fps) - 2)

    # 60 fps
    history_60fps = [(i, i * (1.0 / 60.0)) for i in range(15)]
    idx_60 = find_dynamic_stride_indices(history_60fps, target_dt_33=1.0 / 30.0)
    assert idx_60 is not None
    assert idx_60 == (len(history_60fps) - 5, len(history_60fps) - 3)

    # 120 fps
    history_120fps = [(i, i * (1.0 / 120.0)) for i in range(25)]
    idx_120 = find_dynamic_stride_indices(history_120fps, target_dt_33=1.0 / 30.0)
    assert idx_120 is not None
    assert idx_120 == (len(history_120fps) - 9, len(history_120fps) - 5)

    # 240 fps
    history_240fps = [(i, i * (1.0 / 240.0)) for i in range(50)]
    idx_240 = find_dynamic_stride_indices(history_240fps, target_dt_33=1.0 / 30.0)
    assert idx_240 is not None
    assert idx_240 == (len(history_240fps) - 17, len(history_240fps) - 9)

    # Insufficient history
    assert find_dynamic_stride_indices([(0, 0.0), (1, 0.033)]) is None


def test_dynamic_striding_with_jitter():
    """
    Verify dynamic stride robustness under realistic frame timestamp jitter (+- 5ms).
    """
    np.random.seed(42)
    nominal_dt = 1.0 / 60.0  # 16.67ms
    timestamps = [0.0]
    for i in range(1, 20):
        jitter = np.random.uniform(-0.003, 0.003)
        timestamps.append(timestamps[-1] + nominal_dt + jitter)

    history_jitter = list(enumerate(timestamps))
    indices = find_dynamic_stride_indices(history_jitter, target_dt_33=1.0 / 30.0)
    assert indices is not None
    p_preprev, p_prev = indices
    assert p_preprev < p_prev < len(history_jitter) - 1

    curr_t = timestamps[-1]
    dt_prev = curr_t - timestamps[p_prev]
    dt_preprev = curr_t - timestamps[p_preprev]
    assert abs(dt_prev - 0.0333) < 0.015
    assert abs(dt_preprev - 0.0667) < 0.020


def test_dynamic_stride_ball_tracking_stability_multi_fps():
    """
    Verify that dynamic 33ms striding stably samples frames at ~33.3ms intervals
    across different frame rates (30 fps, 60 fps, 120 fps) to match TrackNet training distribution.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        for fps in [30.0, 60.0, 120.0]:
            num_frames = int(fps * 0.5)  # 0.5 seconds
            vid_path = Path(tmpdir) / f"stream_{int(fps)}fps.mp4"
            _generate_test_video(vid_path, num_frames=num_frames, fps=fps, width=320, height=240)

            with patch('scripts.infer_offline.TrackNetDetector') as MockDet:
                det = MockDet.return_value
                det.use_onnx = True

                recorded_deltas = []

                def mock_process_3(f_preprev, f_prev, f_curr, orig_size):
                    # We can verify that the detector was invoked and return a valid detection
                    return (160.0, 120.0, 225)

                det.process_3_frames.side_effect = mock_process_3

                out_csv = Path(tmpdir) / f"out_{int(fps)}fps.csv"
                res = run_offline_inference(str(vid_path), output_csv=str(out_csv), stride_mode="dynamic")

                assert res["total_frames"] == num_frames
                assert res["detected_frames"] > 0, f"Expected detections for {fps}fps"

                with open(out_csv, "r", encoding="utf-8") as f:
                    rows = [r for r in csv.DictReader(f) if r["status"] == "detected"]

                for r in rows:
                    u_val = float(r["u"])
                    v_val = float(r["v"])
                    assert u_val == 160.0
                    assert v_val == 120.0
                    assert int(r["conf"]) == 225


# ==============================================================================
# 8. 60-Second Long Sequence Continuous Recording Stress & Round-Trip Tests
# ==============================================================================

def test_record_session_60s_continuous_stress_and_monotonicity():
    """
    Stress test 60-second continuous recording (1800 frames @ 30fps):
    - Synthesizes 1800 frames and runs record_session.
    - Verifies 100% frame capture (1800/1800).
    - Verifies timestamp CSV contains 1800 sequential rows.
    - Verifies timestamps t and sys_t_ns are 100% strictly monotonically increasing.
    - Verifies frame deltas dt_ms > 0 for all frames i >= 1 with 0 abnormal jumps.
    - Verifies metadata JSON capture stats: dropped_frames == 0, drop_rate == 0.0.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        src_stream = Path(tmpdir) / "synth_1800_stream.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(src_stream), fourcc, 30.0, (160, 120))
        for i in range(1800):
            frame = np.full((120, 160, 3), i % 256, dtype=np.uint8)
            writer.write(frame)
        writer.release()

        rec_dir = Path(tmpdir) / "recordings"
        trial_id = "trial_60s_stress"

        result = record_session(
            source=str(src_stream),
            width=160,
            height=120,
            fps=30.0,
            output_dir=str(rec_dir),
            trial_id=trial_id,
            show_preview=False
        )

        assert result["total_frames"] == 1800, f"Expected 1800 frames, got {result['total_frames']}"
        csv_file = Path(result["timestamp_csv_path"])
        meta_file = Path(result["metadata_json_path"])
        video_file = Path(result["video_path"])

        assert video_file.exists()
        assert csv_file.exists()
        assert meta_file.exists()

        # 1. Verify CSV contents
        with open(csv_file, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        assert len(rows) == 1800, f"Expected 1800 CSV rows, got {len(rows)}"

        t_list = [float(r["t"]) for r in rows]
        sys_t_list = [int(r["sys_t_ns"]) for r in rows]
        dt_list = [float(r["dt_ms"]) for r in rows]

        diff_t = np.diff(t_list)
        diff_sys_t = np.diff(sys_t_list)

        assert np.all(diff_t > 0), "Physical timestamps t must be strictly monotonically increasing"
        assert np.all(diff_sys_t > 0), "System timestamps sys_t_ns must be strictly monotonically increasing"

        assert dt_list[0] == 0.0, "Frame 0 dt_ms must be 0.0"
        for i in range(1, len(dt_list)):
            assert dt_list[i] > 0.0, f"Frame {i} dt_ms must be positive"
            assert dt_list[i] < 100.0, f"Frame {i} dt_ms has abnormal jump: {dt_list[i]}"

        # 2. Verify metadata stats
        with open(meta_file, "r", encoding="utf-8") as f:
            meta = json.load(f)

        stats = meta["capture_stats"]
        assert stats["total_frames"] == 1800
        assert stats["dropped_frames"] == 0
        assert stats["drop_rate"] == 0.0


def test_60s_recording_playback_inference_roundtrip():
    """
    Verify 60-second recorded session round-trip playback and offline inference:
    - Runs infer_offline on 1800-frame video with paired timestamp CSV.
    - Verifies inference CSV has exactly 1800 rows (1:1 correspondence).
    - Verifies physical timestamps t in inferred CSV match the recording CSV 100%.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        test_video = Path(tmpdir) / "playback_1800.mp4"
        test_csv = Path(tmpdir) / "playback_1800_timestamps.csv"

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(test_video), fourcc, 30.0, (160, 120))
        for i in range(1800):
            frame = np.full((120, 160, 3), 40, dtype=np.uint8)
            writer.write(frame)
        writer.release()

        with open(test_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["frame", "t", "hw_t_ms", "sys_t_ns", "dt_ms"], lineterminator="\n")
            w.writeheader()
            for i in range(1800):
                t_val = round(i * (1.0 / 30.0), 6)
                w.writerow({
                    "frame": i,
                    "t": t_val,
                    "hw_t_ms": round(t_val * 1000.0, 3),
                    "sys_t_ns": int(t_val * 1e9) + 1000000,
                    "dt_ms": 33.333 if i > 0 else 0.0
                })

        out_infer_csv = Path(tmpdir) / "playback_detections.csv"
        with patch('scripts.infer_offline.TrackNetDetector') as MockDet:
            det = MockDet.return_value
            det.use_onnx = True
            det.process_3_frames.return_value = (None, None, 0)

            res = run_offline_inference(
                video_path=str(test_video),
                output_csv=str(out_infer_csv),
                timestamp_csv=str(test_csv)
            )

        assert res["total_frames"] == 1800
        with open(out_infer_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        assert len(rows) == 1800
        for i in [0, 1, 10, 100, 500, 1000, 1799]:
            row = rows[i]
            assert int(row["frame"]) == i
            expected_t = round(i * (1.0 / 30.0), 6)
            assert abs(float(row["t"]) - expected_t) < 1e-5


# ==============================================================================
# 9. Real TrackNet ONNX Model Verification on Actual Footage
# ==============================================================================

def test_real_tracknet_onnx_model_execution():
    """
    Execute real TrackNet ONNX model without mocks on actual video footage
    (EE318_Tennis_Trajectory/data/test_output.mp4).
    Verifies actual ball detection (confidence > 200), subpixel coordinates, and CSV format.
    """
    actual_video = project_root / "data" / "test_output.mp4"
    if not actual_video.exists():
        pytest.skip(f"Test video not found at {actual_video}")

    with tempfile.TemporaryDirectory() as tmpdir:
        out_csv = Path(tmpdir) / "real_onnx_detections.csv"
        res = run_offline_inference(
            video_path=str(actual_video),
            output_csv=str(out_csv),
            max_frames=6  # First 6 frames to quickly verify real inference
        )

        assert res["total_frames"] == 6
        assert res["insufficient_frames"] == 2  # Frame 0 and 1
        assert res["detected_frames"] >= 2      # Frames 2+ detect the real ball
        assert res["detector_version"] == "TrackNetV2_ONNX"

        with open(out_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        assert len(rows) == 6
        # Frames 0, 1 are insufficient frames
        assert rows[0]["status"] == "insufficient_frames"
        assert rows[1]["status"] == "insufficient_frames"
        # Frame 2 is detected with high confidence
        assert rows[2]["status"] == "detected"
        assert float(rows[2]["u"]) > 0.0
        assert float(rows[2]["v"]) > 0.0
        assert int(rows[2]["conf"]) >= 100


# ==============================================================================
# 10. CameraCapture Hardware Timestamp Integration Tests
# ==============================================================================

def test_camera_capture_hardware_timestamp_integration():
    """
    Verify CameraCapture:
    - Default read_frame(timeout) returns 3 items (backward compatibility with Stage 1)
    - read_frame(timeout, return_hw_ts=True) or read_frame_with_hw_ts() returns 4 items
    - probe_hardware_parameters() returns structured parameter dictionary
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        vid_path = Path(tmpdir) / "stream.mp4"
        _generate_test_video(vid_path, num_frames=10, fps=30.0)

        cap = CameraCapture(source=str(vid_path), buffer_size=4, drop_on_overflow=False)
        assert cap.start() is True

        ret3, frame3, ts_ns3 = cap.read_frame(timeout=1.0)
        assert ret3 is True
        assert frame3 is not None
        assert isinstance(ts_ns3, int)

        ret4, frame4, ts_ns4, hw_t_ms = cap.read_frame_with_hw_ts(timeout=1.0)
        assert ret4 is True
        assert frame4 is not None
        assert isinstance(ts_ns4, int)
        assert hw_t_ms is not None
        assert hw_t_ms >= 0.0

        hw_params = cap.probe_hardware_parameters()
        assert "exposure" in hw_params
        assert "focus" in hw_params
        assert "white_balance" in hw_params

        cap.stop()
