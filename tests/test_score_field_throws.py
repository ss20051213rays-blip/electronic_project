import csv
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "EE318_Tennis_Trajectory"))
from scripts import score_field_throws as scoring  # noqa: E402


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def prediction(path, rows):
    write_csv(path, ("ball", "frame", "lead_ms", "count", "status", "X_cm", "Z_cm", "error_cm", "forecast_ms"), rows)


def ledger(path, rows):
    write_csv(path, scoring.LEDGER_FIELDS, rows)


def test_fixed_cutoffs_use_last_update_and_report_failures(tmp_path):
    # Synthetic CSV examples in a temporary test directory; not field data.
    prediction(tmp_path / "a.csv", [
        (1, 19, 250, 2, "INSUFFICIENT_TIME_SPAN"),  # short failed row, at cutoff
        (1, 17, 274, 1, "SUCCESS", 13, 24, 999, 111),
        (1, 26, 200, 5, "PAST", 10, 20, 999, -20),
        (1, 31, 149.99, 8, "SUCCESS", 10, 21, 999, 333),
        (1, 36, 100, 10, "SUCCESS", 16, 28, 999, 222),
        (1, 41, 99.99, 11, "SUCCESS", 10, 20, 999, 1),
        (1, 47, 49.99, 14, "SUCCESS", 10, 21, 999, 172),
        (2, 200, 500, 13, "SUCCESS", 30, 40, 999, 2),
    ])
    prediction(tmp_path / "b.csv", [(2, 10, 250, 12, "SUCCESS", -2, 9, 999, 250)])
    prediction(tmp_path / "no-ref.csv", [(1, 15, 250, 13, "SUCCESS", 100, 102, 999, 250)])
    prediction(tmp_path / "empty.csv", [])
    p = tmp_path / "ledger.csv"
    ledger(p, [
        ("indoor_01", "independent_field", "1", 50, "a.csv", "tape", 10, 20, ""),
        ("indoor_02", "independent_field", "2", 55, "b.csv", "tape", -2, 9, ""),
        ("indoor_03", "independent_field", "1", 52, "no-ref.csv", "missing", "", "", "overlapping marks"),
        ("indoor_04", "independent_field", "1", 51, "empty.csv", "tape", 0, 0, "no detections"),
        ("indoor_05", "independent_field", "1", "", "", "tape", 0, 0, "camera failure"),
    ])

    report = scoring.score_ledger(p)
    assert report["lead_basis"] == "offline_capture_timestamp_not_result_availability"
    assert report["missing_tape_reference_trials"] == ["indoor_03"]
    assert [b["target_ms"] for b in report["bands"]] == [250, 200, 150, 100, 50]
    by_target = {b["target_ms"]: b for b in report["bands"]}
    details = lambda target: by_target[target]["trials"][0]
    assert (details(250)["frame"], details(250)["status"]) == (19, "INSUFFICIENT_TIME_SPAN")
    assert (details(200)["frame"], details(200)["status"]) == (26, "PAST")
    assert details(150)["frame"] == 26
    assert details(100)["frame"] == 36
    assert details(50)["frame"] == 41
    assert details(100)["capture_lead_ms"] == 100
    assert details(100)["error_cm"] == 10
    assert by_target[250]["coverage"] == 2 / 5
    at_100 = by_target[100]
    assert at_100["coverage"] == 3 / 5
    assert at_100["scorable_trials"] == 2
    assert at_100["mae_cm"] == 5
    assert at_100["rmse_cm"] == pytest.approx(math.sqrt(50))
    no_ref, no_rows, no_path = at_100["trials"][2:]
    assert no_ref["prediction_xz_cm"] == (100, 102)
    assert no_ref["error_cm"] is None
    assert no_rows["status"] == no_path["status"] == "NO_UPDATE"
    assert no_path["contact_frame"] is None


@pytest.mark.parametrize("trial,dataset,prediction_csv,source,x,z,error", [
    ("indoor_01", "development", "", "tape", 1, 2, "dataset"),
    ("22", "independent_field", "", "tape", 1, 2, "development trial"),
    ("23_试抛03", "independent_field", "", "tape", 1, 2, "development trial"),
    ("24_试抛04", "independent_field", "", "tape", 1, 2, "development trial"),
    ("indoor_01", "independent_field", "22_试抛02/全图提前预测.csv", "tape", 1, 2, "development trial"),
    ("indoor_01", "independent_field", "15_试抛01/区域提前预测.csv", "tape", 1, 2, "development trial"),
    ("indoor_01", "independent_field", "", "video", 1, 2, "tape coordinates"),
    ("indoor_01", "independent_field", "", "missing", 1, "", "tape coordinates"),
    ("indoor_01", "independent_field", "", "tape", 1, "", "finite number"),
    ("indoor_01", "independent_field", "", "tape", "NaN", 1, "finite number"),
])
def test_rejects_development_runs_and_invalid_reference(tmp_path, trial, dataset, prediction_csv, source, x, z, error):
    p = tmp_path / "ledger.csv"
    ledger(p, [(trial, dataset, 1, 50, prediction_csv, source, x, z, "")])
    with pytest.raises(ValueError, match=error):
        scoring.score_ledger(p)


@pytest.mark.parametrize("frames,leads,contact,error", [
    ((20, 25), (100, 50), 25, "invalid pre-contact"),
    ((20, 20), (100, 50), 26, "duplicate frames"),
    ((20, 21), (100, 150), 26, "increasing lead_ms"),
    ((20, 21), (100, 0), 26, "invalid pre-contact"),
])
def test_rejects_invalid_prediction_timing(tmp_path, frames, leads, contact, error):
    prediction(tmp_path / "a.csv", [(1, frame, lead, 10, "SUCCESS", 2, 4) for frame, lead in zip(frames, leads)])
    p = tmp_path / "ledger.csv"
    ledger(p, [("indoor_01", "independent_field", "1", contact, "a.csv", "tape", 1, 2, "")])
    with pytest.raises(ValueError, match=error):
        scoring.score_ledger(p)


def test_cli_template_and_no_valid_predictions(tmp_path):
    cli = [sys.executable, str(Path(scoring.__file__))]
    header = subprocess.check_output([*cli, "--template"], text=True)
    assert header.strip().split(",") == list(scoring.LEDGER_FIELDS)
    p = tmp_path / "ledger.csv"
    ledger(p, [("indoor_01", "independent_field", 1, "", "", "missing", "", "", "failed")])
    report = json.loads(subprocess.check_output([*cli, str(p)], text=True))
    for band in report["bands"]:
        assert band["coverage"] == 0
        assert band["scorable_trials"] == 0
        assert band["mae_cm"] is band["rmse_cm"] is None
