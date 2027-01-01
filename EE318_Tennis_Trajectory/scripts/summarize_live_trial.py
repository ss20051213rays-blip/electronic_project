"""Summarize a Tennis Live recording without treating overlay submission as display."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def latency_ms(values):
    if not values:
        return None
    values = sorted(value / 1e6 for value in values)
    return dict(count=len(values), median=median(values), p95=values[math.ceil(.95 * len(values)) - 1], max=values[-1])


def summarize(trial, contact=None, start=None):
    stamps = rows(trial / "时间戳.csv")
    times = [int(row["monotonic_ns"]) for row in stamps]
    if len(times) < 2 or any(int(row["frame"]) != i for i, row in enumerate(stamps)) or any(
        a >= b for a, b in zip(times, times[1:])
    ):
        raise ValueError("Expected at least two contiguous raw frames and a strictly increasing read clock")
    if start is not None and contact is None:
        raise ValueError("--start-frame requires --contact-frame")
    start = 0 if start is None else start
    if contact is not None and not 0 <= start < contact < len(times):
        raise ValueError("Annotated flight interval is outside the recording")

    records = []
    for row in rows(trial / "实时分析提交.csv"):
        frame, read, available = (int(row[key]) for key in ("frame", "capture_read_ns", "result_available_ns"))
        submitted = int(row["overlay_submit_ns"]) if row["overlay_submit_ns"] else None
        if not 0 <= frame < len(times) or read != times[frame] or available < read or (
            submitted is not None and submitted < available
        ) or (records and frame <= records[-1][0]):
            raise ValueError(f"F{frame}: live timing does not align with the raw capture clock/order")
        landed = row["fit_status"] == "SUCCESS" and all(row[key] for key in ("landing_x_m", "landing_z_m"))
        records.append((frame, read, available, submitted, row["fit_status"], landed))

    duration = (times[-1] - times[0]) / 1e9
    summary = dict(capture_frames=len(times), capture_span_s=duration, capture_fps=(len(times) - 1) / duration,
                   analysis_frames=len(records), analysis_fraction=len(records) / len(times),
                   overlay_frames=sum(row[3] is not None for row in records),
                   result_after_read_ms=latency_ms([a - t for _, t, a, *_ in records]),
                   overlay_submit_after_read_ms=latency_ms([s - t for _, t, _, s, *_ in records if s is not None]),
                   presentation_measured=False)
    if contact is not None:
        flight = [row for row in records if start <= row[0] < contact]
        landing = [row for row in flight if row[5]]
        hit = times[contact]
        summary.update(start_frame=start, contact_frame=contact,
                       first_landing_result_lead_ms=(hit - landing[0][2]) / 1e6 if landing else None,
                       first_landing_overlay_submit_lead_ms=next(((hit - row[3]) / 1e6 for row in landing if row[3] is not None), None),
                       contact_time_basis="annotated_contact_frame_camera_read_not_physical_exposure",
                       bands=[])
        for target in (250, 200, 150, 100, 50):
            cutoff = hit - target * 1_000_000
            row = next((entry for entry in reversed(flight) if entry[2] <= cutoff), None)
            summary["bands"].append(dict(target_ms=target, frame=row[0] if row else None,
                                         fit_status=row[4] if row else "NO_UPDATE",
                                         has_prediction=bool(row and row[5]),
                                         result_lead_ms=(hit - row[2]) / 1e6 if row else None,
                                         same_result_overlay_submit_lead_ms=(hit - row[3]) / 1e6 if row and row[3] is not None else None))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--contact-frame", type=int)
    parser.add_argument("--start-frame", type=int)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.trial, args.contact_frame, args.start_frame), indent=2, allow_nan=False))
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
