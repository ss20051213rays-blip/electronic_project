import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "EE318_Tennis_Trajectory"))
from scripts.summarize_live_trial import summarize


def setup_trial(path, stamp=1_100_000_000):
    (path / "时间戳.csv").write_text(
        "frame,t,monotonic_ns\n0,0,1000000000\n1,.1,1100000000\n2,.2,1200000000\n3,.3,1300000000\n"
    )
    (path / "实时分析提交.csv").write_text(
        "frame,capture_read_ns,result_available_ns,overlay_submit_ns,fit_status,landing_x_m,landing_z_m\n"
        f"1,{stamp},1150000000,1220000000,SUCCESS,.9,1.7\n"
        "2,1200000000,1220000000,,INSUFFICIENT_TIME_SPAN,,\n"
    )


def test_live_timestamps_and_cutoff_use_result_availability(tmp_path):
    setup_trial(tmp_path)
    d = summarize(tmp_path, contact=3, start=1)
    assert d["capture_fps"] == pytest.approx(10)
    assert d["analysis_frames"] == 2 and d["overlay_frames"] == 1
    assert d["result_after_read_ms"]["median"] == 35
    assert d["first_landing_result_lead_ms"] == 150
    assert d["first_landing_overlay_submit_lead_ms"] == 80
    assert not d["presentation_measured"]
    bands = {b["target_ms"]: b for b in d["bands"]}
    assert bands[200]["fit_status"] == "NO_UPDATE"
    assert bands[150]["frame"] == 1 and bands[150]["has_prediction"]
    assert bands[50]["frame"] == 2 and not bands[50]["has_prediction"]


def test_live_result_must_match_its_raw_frame(tmp_path):
    setup_trial(tmp_path, stamp=1_099_999_999)
    with pytest.raises(ValueError, match="does not align"):
        summarize(tmp_path)
