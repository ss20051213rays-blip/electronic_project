#!/usr/bin/env python3
"""
scripts/annotate_frames.py

Stage 2 independent 100% manual ground-truth annotator (100-200 frames).
Strict 9-column schema:
  frame,t,u_pred,v_pred,u_gt,v_gt,annotator,is_readable,quality_flag

Design guarantees:
  - True Ground-Truth Independence: u_gt/v_gt are NEVER auto-populated from u_pred/v_pred.
  - Unreadable / heavily occluded frames are kept explicitly with is_readable=False
    (never silently dropped from the validation CSV).
  - Resumable: re-opening an existing output CSV preserves completed annotations.
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


ANNOTATION_FIELDNAMES = [
    "frame",
    "t",
    "u_pred",
    "v_pred",
    "u_gt",
    "v_gt",
    "annotator",
    "is_readable",
    "quality_flag",
]

VALID_QUALITY_FLAGS = ("clear", "motion_blur", "far_dim", "no_ball", "occluded_or_out", "unlabeled")


def load_timestamp_map(timestamp_csv: Optional[Path]) -> Dict[int, float]:
    mapping: Dict[int, float] = {}
    if not timestamp_csv or not Path(timestamp_csv).is_file():
        return mapping
    with open(timestamp_csv, mode="r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                mapping[int(row["frame"])] = float(row["t"])
            except (KeyError, ValueError, TypeError):
                continue
    return mapping


def load_pred_map(pred_csv: Optional[Path]) -> Dict[int, Tuple[str, str]]:
    mapping: Dict[int, Tuple[str, str]] = {}
    if not pred_csv or not Path(pred_csv).is_file():
        return mapping
    with open(pred_csv, mode="r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                idx = int(row["frame"])
                u = str(row.get("u", "")).strip()
                v = str(row.get("v", "")).strip()
                mapping[idx] = (u, v)
            except (KeyError, ValueError, TypeError):
                continue
    return mapping


def sample_validation_frames(
    video_path: Path,
    num_frames: int = 150,
    timestamp_csv: Optional[Path] = None,
    pred_csv: Optional[Path] = None,
    annotator: str = "human",
    stride_step: Optional[int] = None,
) -> List[Dict[str, str]]:
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    if timestamp_csv is None:
        auto_ts = video_path.parent / f"{video_path.stem}_timestamps.csv"
        if auto_ts.is_file():
            timestamp_csv = auto_ts

    ts_map = load_timestamp_map(timestamp_csv)
    pred_map = load_pred_map(pred_csv)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0:
        fps = 30.0
    if total_frames <= 0:
        cnt = 0
        while cap.read()[0]:
            cnt += 1
        total_frames = cnt
    cap.release()

    if total_frames <= 0:
        raise RuntimeError(f"Video has zero readable frames: {video_path}")

    if stride_step is not None and stride_step > 0:
        indices = list(range(0, total_frames, stride_step))[:num_frames]
    else:
        n_sample = min(max(1, int(num_frames)), total_frames)
        indices = sorted({int(round(i)) for i in np.linspace(0, total_frames - 1, n_sample)})

    rows: List[Dict[str, str]] = []
    for idx in indices:
        t_sec = ts_map[idx] if idx in ts_map else float(idx / fps)
        u_pred, v_pred = pred_map.get(idx, ("", ""))
        rows.append(
            {
                "frame": str(idx),
                "t": f"{t_sec:.6f}",
                "u_pred": u_pred,
                "v_pred": v_pred,
                "u_gt": "",
                "v_gt": "",
                "annotator": annotator,
                "is_readable": "True",
                "quality_flag": "unlabeled",
            }
        )
    return rows


def load_annotation_csv(csv_path: Path) -> List[Dict[str, str]]:
    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty annotation CSV: {csv_path}")
        rows = []
        for raw in reader:
            row = {col: str(raw.get(col, "")).strip() for col in ANNOTATION_FIELDNAMES}
            rows.append(row)
        return rows


def save_annotation_csv(csv_path: Path, rows: List[Dict[str, str]]) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ANNOTATION_FIELDNAMES, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in ANNOTATION_FIELDNAMES})


def validate_annotation_csv(csv_path: Path) -> Dict[str, int]:
    csv_path = Path(csv_path)
    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ANNOTATION_FIELDNAMES:
            raise ValueError(
                f"Invalid schema in {csv_path}: expected {ANNOTATION_FIELDNAMES}, got {reader.fieldnames}"
            )
        rows = list(reader)

    stats = {
        "total": len(rows),
        "annotated_ball": 0,
        "no_ball": 0,
        "unreadable": 0,
        "unlabeled": 0,
    }
    for row in rows:
        readable = str(row["is_readable"]).strip()
        if readable not in ("True", "False"):
            raise ValueError(f"Invalid is_readable value '{readable}' at frame {row['frame']}")
        qflag = str(row["quality_flag"]).strip()
        has_gt = bool(str(row["u_gt"]).strip() and str(row["v_gt"]).strip())
        if readable == "False":
            stats["unreadable"] += 1
        elif qflag == "unlabeled":
            stats["unlabeled"] += 1
        elif has_gt:
            stats["annotated_ball"] += 1
        elif qflag == "no_ball":
            stats["no_ball"] += 1
        else:
            stats["unlabeled"] += 1
    return stats


def _read_frame_at(cap: cv2.VideoCapture, frame_idx: int) -> Optional[np.ndarray]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
    ret, frame = cap.read()
    return frame if ret and frame is not None else None


def run_interactive_annotator(
    video_path: Path,
    output_csv: Path,
    annotator: str = "human",
    num_frames: int = 150,
    timestamp_csv: Optional[Path] = None,
    pred_csv: Optional[Path] = None,
    stride_step: Optional[int] = None,
    show_pred: bool = False,
) -> None:
    output_csv = Path(output_csv)
    if output_csv.is_file():
        rows = load_annotation_csv(output_csv)
        print(f"[annotate] Resuming {len(rows)} rows from {output_csv}")
    else:
        rows = sample_validation_frames(
            video_path=video_path,
            num_frames=num_frames,
            timestamp_csv=timestamp_csv,
            pred_csv=pred_csv,
            annotator=annotator,
            stride_step=stride_step,
        )
        save_annotation_csv(output_csv, rows)
        print(f"[annotate] Sampled {len(rows)} frames -> {output_csv}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    win_name = "Stage 2 Manual GT Annotator | Left-Click=Mark | 1=Clear 2=Blur 3=Dim N=NoBall U=Unreadable | A/D=Nav | S=Save | Q=Quit"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    state = {"idx": 0, "mouse_x": 0, "mouse_y": 0}
    # Start at first unlabeled row if resuming
    for i, r in enumerate(rows):
        if r["quality_flag"] == "unlabeled":
            state["idx"] = i
            break

    def on_mouse(event, x, y, flags, param):
        state["mouse_x"] = x
        state["mouse_y"] = y
        row = rows[state["idx"]]
        if event == cv2.EVENT_LBUTTONDOWN:
            row["u_gt"] = f"{float(x):.2f}"
            row["v_gt"] = f"{float(y):.2f}"
            row["is_readable"] = "True"
            if row["quality_flag"] in ("unlabeled", "no_ball", "occluded_or_out"):
                row["quality_flag"] = "clear"
            row["annotator"] = annotator
        elif event == cv2.EVENT_RBUTTONDOWN:
            row["u_gt"] = ""
            row["v_gt"] = ""

    cv2.setMouseCallback(win_name, on_mouse)

    try:
        while True:
            cur = state["idx"]
            row = rows[cur]
            f_idx = int(row["frame"])
            frame = _read_frame_at(cap, f_idx)
            if frame is None:
                frame = np.zeros((720, 1280, 3), dtype=np.uint8)

            vis = frame.copy()
            h, w = vis.shape[:2]

            if show_pred and row["u_pred"] and row["v_pred"]:
                px, py = int(round(float(row["u_pred"]))), int(round(float(row["v_pred"])))
                cv2.drawMarker(vis, (px, py), (255, 180, 0), cv2.MARKER_TILTED_CROSS, 14, 1)

            if row["u_gt"] and row["v_gt"]:
                gx, gy = int(round(float(row["u_gt"]))), int(round(float(row["v_gt"])))
                cv2.circle(vis, (gx, gy), 9, (0, 255, 0), 2)
                cv2.drawMarker(vis, (gx, gy), (0, 255, 255), cv2.MARKER_CROSS, 14, 1)

            # 4x zoom loupe around cursor in top-right corner
            mx = int(np.clip(state["mouse_x"], 0, w - 1))
            my = int(np.clip(state["mouse_y"], 0, h - 1))
            half = 24
            x0, x1 = max(0, mx - half), min(w, mx + half)
            y0, y1 = max(0, my - half), min(h, my + half)
            patch = vis[y0:y1, x0:x1]
            if patch.size > 0:
                zoom = cv2.resize(patch, (192, 192), interpolation=cv2.INTER_NEAREST)
                cv2.drawMarker(zoom, (96, 96), (0, 0, 255), cv2.MARKER_CROSS, 14, 1)
                vis[10:202, w - 202 : w - 10] = zoom
                cv2.rectangle(vis, (w - 202, 10), (w - 10, 202), (255, 255, 255), 1)

            done_cnt = sum(1 for r in rows if r["quality_flag"] != "unlabeled")
            hud1 = f"[{cur + 1}/{len(rows)}] Frame {f_idx} (t={row['t']}s) | Done: {done_cnt}/{len(rows)}"
            hud2 = f"GT=({row['u_gt'] or '-'}, {row['v_gt'] or '-'}) | readable={row['is_readable']} | flag={row['quality_flag']}"
            cv2.rectangle(vis, (10, 8), (760, 68), (0, 0, 0), -1)
            cv2.putText(vis, hud1, (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 255, 255), 2)
            cv2.putText(vis, hud2, (18, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)

            cv2.imshow(win_name, vis)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("s"):
                save_annotation_csv(output_csv, rows)
                print(f"[annotate] Saved progress to {output_csv}")
            elif key in (ord("d"), 32, 83):
                state["idx"] = min(len(rows) - 1, cur + 1)
            elif key in (ord("a"), 81):
                state["idx"] = max(0, cur - 1)
            elif key == ord("1"):
                row["is_readable"] = "True"
                row["quality_flag"] = "clear"
            elif key == ord("2"):
                row["is_readable"] = "True"
                row["quality_flag"] = "motion_blur"
            elif key == ord("3"):
                row["is_readable"] = "True"
                row["quality_flag"] = "far_dim"
            elif key == ord("n"):
                row["u_gt"] = ""
                row["v_gt"] = ""
                row["is_readable"] = "True"
                row["quality_flag"] = "no_ball"
                state["idx"] = min(len(rows) - 1, cur + 1)
            elif key == ord("u"):
                row["u_gt"] = ""
                row["v_gt"] = ""
                row["is_readable"] = "False"
                row["quality_flag"] = "occluded_or_out"
                state["idx"] = min(len(rows) - 1, cur + 1)
            elif key == ord("z"):
                row["u_gt"] = ""
                row["v_gt"] = ""
                row["quality_flag"] = "unlabeled"
    finally:
        save_annotation_csv(output_csv, rows)
        cap.release()
        cv2.destroyAllWindows()
        summary = validate_annotation_csv(output_csv)
        print(f"[annotate] Saved {output_csv}. Summary: {summary}")


def main():
    parser = argparse.ArgumentParser(description="Stage 2 manual ground-truth annotator (9-column CSV).")
    parser.add_argument("--video", required=True, help="Isolated validation video path")
    parser.add_argument("--output-csv", required=True, help="Output 9-column annotation CSV path")
    parser.add_argument("--annotator", default="human", help="Annotator identifier")
    parser.add_argument("--num-frames", type=int, default=150, help="Number of frames to sample (100-200)")
    parser.add_argument("--stride-step", type=int, default=None, help="Optional fixed frame sampling stride")
    parser.add_argument("--timestamp-csv", default=None, help="Optional paired timestamp CSV")
    parser.add_argument("--pred-csv", default=None, help="Optional prediction CSV for u_pred/v_pred columns")
    parser.add_argument("--show-pred", action="store_true", help="Overlay u_pred/v_pred marker (off by default)")
    parser.add_argument("--init-only", action="store_true", help="Generate template CSV without opening GUI")
    parser.add_argument("--validate-only", action="store_true", help="Validate existing annotation CSV and exit")
    args = parser.parse_args()

    out_csv = Path(args.output_csv)
    if args.validate_only:
        stats = validate_annotation_csv(out_csv)
        print(f"[validate] {out_csv}: {stats}")
        return

    if args.init_only:
        rows = sample_validation_frames(
            video_path=Path(args.video),
            num_frames=args.num_frames,
            timestamp_csv=Path(args.timestamp_csv) if args.timestamp_csv else None,
            pred_csv=Path(args.pred_csv) if args.pred_csv else None,
            annotator=args.annotator,
            stride_step=args.stride_step,
        )
        save_annotation_csv(out_csv, rows)
        print(f"[init-only] Created {out_csv} with {len(rows)} sampled frames.")
        return

    run_interactive_annotator(
        video_path=Path(args.video),
        output_csv=out_csv,
        annotator=args.annotator,
        num_frames=args.num_frames,
        timestamp_csv=Path(args.timestamp_csv) if args.timestamp_csv else None,
        pred_csv=Path(args.pred_csv) if args.pred_csv else None,
        stride_step=args.stride_step,
        show_pred=args.show_pred,
    )


if __name__ == "__main__":
    main()
