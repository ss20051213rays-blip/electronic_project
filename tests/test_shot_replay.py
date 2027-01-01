import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1] / "EE318_Tennis_Trajectory"
sys.path.insert(0, str(PROJECT))
from scripts import build_shot_replay as replay


def test_read_times_rejects_inconsistent_clock(tmp_path):
    path = tmp_path / "time.csv"
    path.write_text("frame,t,monotonic_ns\n0,0,100\n1,0.015,101\n")
    with pytest.raises(ValueError, match="monotonic clock"):
        replay.read_times(path)


def test_read_times_rejects_missing_frame(tmp_path):
    path = tmp_path / "time.csv"
    path.write_text("frame,t,monotonic_ns\n0,0,100\n2,0.015,15000100\n")
    with pytest.raises(ValueError, match="contiguous"):
        replay.read_times(path)


def test_real_trial_23_bundle(tmp_path):
    group = replay.DEFAULT_GROUP
    trial = replay.ARCHIVE / "采集记录" / group
    video = replay.ARCHIVE / "视频" / group / "试抛.mp4"
    if not video.is_file() or not (trial / "灰度原帧.npy").is_file():
        pytest.skip("Station A source footage is intentionally local-only")
    out = tmp_path / "trial23"
    replay.build(trial, video, out)
    d = json.loads((out / "manifest.json").read_text())
    frames = {entry["frame"]: entry for entry in d["frames"]}
    assert d["session_id"] == "session_d8d3e0a9"
    assert d["source_frame_count"] == 1178 and list(frames) == list(range(179, 306))
    assert len(list((out / "frames").glob("*.jpg"))) == 127
    assert frames[190]["observed_uv"] and frames[190]["position_m"] is None
    assert frames[190]["fit_status"] == "INSUFFICIENT_OBSERVATIONS" and frames[190]["prediction"] is None
    f = frames[249]
    assert f["observation_count"] == 58
    assert f["capture_s"] == pytest.approx(2.07925, abs=1e-5)
    assert f["position_m"] == pytest.approx([.6171, .4669, 1.7165], abs=5e-5)
    assert f["prediction"]["landing_xz_m"] == pytest.approx([.8700, 1.7228], abs=5e-5)
    assert f["prediction"]["remaining_ms"] == pytest.approx(105.29, abs=.005)
    assert all(row["prediction"] is None for n, row in frames.items() if n >= 262)
    assert d["reference"]["frame"] == 262 and d["reference"]["source"] == "video_estimate"
    assert d["reference"]["landing_xz_m"] == pytest.approx([.8563, 1.8092], abs=6e-5)
    assert d["reconstruction"]["points"][-1]["frame"] == 261
    peak = cv2.imread(str(out / "frames" / "249.jpg"), cv2.IMREAD_GRAYSCALE).astype(float)
    raw = np.load(trial / "灰度原帧.npy", mmap_mode="r")
    assert min([248, 249, 250], key=lambda n: np.mean(abs(peak - raw[n]))) == 249
    with (trial / "全图提前预测.csv").open() as stream:
        for row in csv.DictReader(stream):
            actual = frames[int(row["frame"])]
            assert actual["observation_count"] == int(row["count"])
            assert actual["fit_status"] == row["status"]
            if actual["prediction"]:
                assert [x * 100 for x in actual["prediction"]["landing_xz_m"]] == pytest.approx(
                    [float(row["X_cm"]), float(row["Z_cm"])], abs=.005)
