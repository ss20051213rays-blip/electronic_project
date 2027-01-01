"""Score first-contact landing predictions against independent tape measurements.

From the repository root:
  python scripts/score_field_throws.py --template > ledger.csv
  python scripts/score_field_throws.py ledger.csv > field_scores.json

Ledger header:
  trial_id,dataset,ball,contact_frame,prediction_csv,reference_source,gt_x_cm,gt_z_cm,note

Use one row per independently collected throw (including failures), with dataset
`independent_field`. Set `reference_source` to `tape` only for a measured first
ground imprint, supplying both signed tape coordinates in cm (marker 10's
top-left, +X toward 14, +Z from 14 toward 13). If no imprint was measurable, use
`missing`, leave both coordinates blank, and record the reason in `note`.
`prediction_csv` is the CSV from evaluate_throw_prefix.py (path relative to the
ledger, or absolute), and `ball` and `contact_frame` link it to the annotated
first-contact interval. Leave the path blank if no predictions were produced;
the trial still counts toward coverage. Do not include any development trials.

The input CSV's lead_ms is an offline capture-time difference (rounded to 0.01
ms), not the actual lead at result availability or screen presentation. Neither
its video-relative error_cm nor its predicted forecast_ms is used for scoring.
"""

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


TARGETS_MS = (250, 200, 150, 100, 50)
LEDGER_FIELDS = (
    "trial_id", "dataset", "ball", "contact_frame", "prediction_csv",
    "reference_source", "gt_x_cm", "gt_z_cm", "note",
)
PREDICTION_FIELDS = ("ball", "frame", "lead_ms", "status", "X_cm", "Z_cm")
DEVELOPMENT_GROUP = re.compile(r"^(?:15|22|23|24)_试抛")


@dataclass(frozen=True)
class Update:
    frame: int
    lead_ms: float
    status: str
    landing_cm: Optional[tuple[float, float]]


def _rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        missing = set(required) - set(header)
        if missing or len(set(header)) != len(header):
            raise ValueError(f"{path}: invalid CSV header (missing: {', '.join(sorted(missing)) or 'none'})")
        for row in reader:
            where = f"{path}:{reader.line_num}"
            if None in row:
                raise ValueError(f"{where}: too many columns")
            yield {k: (v or "").strip() for k, v in row.items()}, where


def _number(value, where, field):
    try:
        number = float(value)
        if math.isfinite(number):
            return number
    except ValueError:
        pass
    raise ValueError(f"{where}: {field} must be a finite number")


def _frame(value, where, field):
    if not re.fullmatch(r"[0-9]+", value):
        raise ValueError(f"{where}: {field} must be a nonnegative frame number")
    return int(value)


def _updates(path, ball, contact):
    items = []
    for row, where in _rows(path, PREDICTION_FIELDS):
        if not row["ball"]:
            raise ValueError(f"{where}: missing ball identifier")
        if row["ball"] != ball:
            continue
        frame = _frame(row["frame"], where, "frame")
        lead = _number(row["lead_ms"], where, "lead_ms")
        status = row["status"]
        if not status or frame >= contact or lead <= 0:
            raise ValueError(f"{where}: invalid pre-contact update for contact frame {contact}")
        landing = None
        if status == "SUCCESS":
            landing = tuple(_number(row[axis], where, axis) for axis in ("X_cm", "Z_cm"))
        items.append(Update(frame, lead, status, landing))
    items.sort(key=lambda item: item.frame)
    for old, new in zip(items, items[1:]):
        if old.frame == new.frame or old.lead_ms < new.lead_ms:
            raise ValueError(f"{path}: duplicate frames or increasing lead_ms for ball {ball}")
    return items


def score_ledger(path: Path):
    details = {target: [] for target in TARGETS_MS}
    trial_ids, prediction_ids = set(), set()
    missing_reference_ids = []
    for row, where in _rows(path, LEDGER_FIELDS[:-1]):
        trial, ball = row["trial_id"], row["ball"]
        if not trial or not ball or trial in trial_ids:
            raise ValueError(f"{where}: trial_id must be unique and nonempty; ball must be nonempty")
        if row["dataset"] != "independent_field":
            raise ValueError(f"{where}: dataset must be independent_field (exclude development trials)")
        trial_ids.add(trial)
        prediction = path.parent / row["prediction_csv"] if row["prediction_csv"] else None
        parts = (*prediction.parts, *prediction.resolve().parts) if prediction else ()
        if trial in {"15", "22", "23", "24"} or any(DEVELOPMENT_GROUP.match(p) for p in (trial, *parts)):
            raise ValueError(f"{where}: known development trial cannot enter independent scoring")

        source = row["reference_source"]
        reference = None
        if source == "tape":
            reference = tuple(_number(row[axis], where, axis) for axis in ("gt_x_cm", "gt_z_cm"))
        elif source == "missing" and not (row["gt_x_cm"] or row["gt_z_cm"]):
            missing_reference_ids.append(trial)
        else:
            raise ValueError(f"{where}: use tape coordinates or mark both coordinates missing")

        contact = None
        if row["contact_frame"] or prediction is not None:
            contact = _frame(row["contact_frame"], where, "contact_frame")
        updates = []
        if prediction is not None:
            key = prediction.resolve(), ball
            if key in prediction_ids:
                raise ValueError(f"{where}: prediction CSV and ball already used by another trial")
            prediction_ids.add(key)
            updates = _updates(prediction, ball, contact)

        for target, entries in details.items():
            # First choose the latest eligible update, then check its status.
            # An older successful fit cannot stand in for a failed update.
            update = next((item for item in reversed(updates) if item.lead_ms >= target), None)
            landing = update.landing_cm if update else None
            entries.append({
                "trial_id": trial, "ball": ball, "contact_frame": contact,
                "reference_source": source, "reference_xz_cm": reference,
                "frame": update.frame if update else None,
                "capture_lead_ms": update.lead_ms if update else None,
                "status": update.status if update else "NO_UPDATE",
                "prediction_xz_cm": landing,
                "error_cm": math.dist(landing, reference) if landing is not None and reference is not None else None,
                "note": row.get("note", ""),
            })

    if not trial_ids:
        raise ValueError(f"{path}: no independent trials to score")
    bands = []
    for target, entries in details.items():
        errors = [entry["error_cm"] for entry in entries if entry["error_cm"] is not None]
        count = len(entries)
        valid = sum(entry["prediction_xz_cm"] is not None for entry in entries)
        bands.append({
            "target_ms": target, "total_trials": count, "valid_predictions": valid,
            "coverage": valid / count, "scorable_trials": len(errors),
            "mae_cm": math.fsum(errors) / len(errors) if errors else None,
            "rmse_cm": math.hypot(*errors) / math.sqrt(len(errors)) if errors else None,
            "trials": entries,
        })
    return {
        "lead_basis": "offline_capture_timestamp_not_result_availability",
        "missing_tape_reference_trials": missing_reference_ids,
        "bands": bands,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("ledger", type=Path, nargs="?", help="score an independent field ledger as JSON")
    mode.add_argument("--template", action="store_true", help="print the empty ledger CSV header")
    args = parser.parse_args(argv)
    if args.template:
        csv.writer(sys.stdout, lineterminator="\n").writerow(LEDGER_FIELDS)
        return
    try:
        print(json.dumps(score_ledger(args.ledger), ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
