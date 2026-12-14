#!/usr/bin/env python3
"""
scripts/evaluate_stage2_detectors.py

Stage 2.4 three-way detector benchmark & independent ground-truth evaluator:
  1. --bench-latency: Measures Mac/Edge CPU inference latency (ms/frame) for
     tracknet_full.onnx, tracknet_full_int8.onnx, tracknet_mono*.onnx (if present),
     local ROI crops (256x256 native ROI & 384x216->640x360), and MonoBallTracker v2.
  2. --video + --gt-csv: Evaluates raw visual detections against 100% manually
     annotated 9-column ground truth (from annotate_frames.py), explicitly reporting
     is_readable=False frames, Precision, Recall, F1, Mean/Median/RMSE pixel error,
     and dynamic 33ms vs stride-1 comparisons.
"""

import argparse
import csv
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.annotate_frames import load_annotation_csv  # noqa: E402
from scripts.infer_offline import run_offline_inference  # noqa: E402
from src.mono_tracker import MonoBallTracker  # noqa: E402
from src.tracknet_detector import TrackNetDetector  # noqa: E402


def _parse_float(val: str) -> Optional[float]:
    s = str(val or "").strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def evaluate_predictions_against_gt(
    gt_rows: List[Dict[str, str]],
    pred_by_frame: Dict[int, Tuple[Optional[float], Optional[float]]],
    match_radius: float = 10.0,
) -> Dict:
    """
    Evaluate frame predictions against 9-column human-annotated ground truth.
    is_readable == 'False' frames are excluded from accuracy counts and reported explicitly.
    """
    tp = 0
    fp = 0
    tn = 0
    fn = 0
    unreadable_count = 0
    unlabeled_count = 0
    pos_gt_total = 0
    neg_gt_total = 0
    tp_errors: List[float] = []
    pos_det_errors: List[float] = []

    for row in gt_rows:
        frame_idx = int(row["frame"])
        is_readable = str(row.get("is_readable", "True")).strip() == "True"
        qflag = str(row.get("quality_flag", "")).strip()
        if not is_readable:
            unreadable_count += 1
            continue
        if qflag == "unlabeled":
            unlabeled_count += 1
            continue

        u_gt = _parse_float(row.get("u_gt", ""))
        v_gt = _parse_float(row.get("v_gt", ""))
        has_gt = (u_gt is not None) and (v_gt is not None)

        u_pred, v_pred = pred_by_frame.get(frame_idx, (None, None))
        has_pred = (u_pred is not None) and (v_pred is not None)

        if has_gt:
            pos_gt_total += 1
            if has_pred:
                err = math.hypot(u_pred - u_gt, v_pred - v_gt)
                pos_det_errors.append(err)
                if err <= match_radius:
                    tp += 1
                    tp_errors.append(err)
                else:
                    fp += 1
            else:
                fn += 1
        else:
            neg_gt_total += 1
            if has_pred:
                fp += 1
            else:
                tn += 1

    eps = 1e-15
    precision = tp / (tp + fp + eps) if (tp + fp) > 0 else 0.0
    recall = tp / (pos_gt_total + eps) if pos_gt_total > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "total_gt_rows": len(gt_rows),
        "unreadable_excluded": unreadable_count,
        "unlabeled_excluded": unlabeled_count,
        "positive_gt": pos_gt_total,
        "negative_gt": neg_gt_total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "match_radius_px": float(match_radius),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "mean_err_px": float(np.mean(tp_errors)) if tp_errors else None,
        "median_err_px": float(np.median(tp_errors)) if tp_errors else None,
        "rmse_px": float(np.sqrt(np.mean(np.square(tp_errors)))) if tp_errors else None,
        "all_pos_det_mean_err_px": float(np.mean(pos_det_errors)) if pos_det_errors else None,
    }


def load_detection_csv_predictions(csv_path: Path) -> Dict[int, Tuple[Optional[float], Optional[float]]]:
    preds: Dict[int, Tuple[Optional[float], Optional[float]]] = {}
    with open(csv_path, mode="r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                idx = int(row["frame"])
            except (KeyError, ValueError, TypeError):
                continue
            if str(row.get("status", "")).strip() == "detected":
                u = _parse_float(row.get("u", ""))
                v = _parse_float(row.get("v", ""))
                preds[idx] = (u, v)
            else:
                preds[idx] = (None, None)
    return preds


def benchmark_cpu_latency(
    model_paths: Sequence[Path],
    warmup: int = 3,
    iters: int = 10,
) -> List[Dict]:
    results: List[Dict] = []

    # 1. MonoBallTracker v2 baseline on 1280x720 frame
    mono = MonoBallTracker()
    dummy_gray = np.full((720, 1280), 40, dtype=np.uint8)
    for i in range(warmup + iters):
        frame = dummy_gray.copy()
        cv2.circle(frame, (200 + i * 5, 300), 6, 230, -1)
        t0 = time.perf_counter()
        mono.process_frame(frame, dt=1.0 / 120.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if i == warmup:
            times_mono = [elapsed_ms]
        elif i > warmup:
            times_mono.append(elapsed_ms)
    results.append(
        {
            "engine": "MonoBallTracker_v2",
            "mode": "1280x720_gray",
            "mean_ms": round(float(np.mean(times_mono)), 3),
            "median_ms": round(float(np.median(times_mono)), 3),
            "p95_ms": round(float(np.percentile(times_mono, 95)), 3),
            "fps_equiv": round(1000.0 / max(1e-6, float(np.mean(times_mono))), 1),
        }
    )

    # 2. ONNX models (full 640x360, 256x256 ROI crop, and 384x216->640x360 simulated ROI)
    f0 = np.full((720, 1280, 3), 40, dtype=np.uint8)
    f1 = np.full((720, 1280, 3), 45, dtype=np.uint8)
    f2 = np.full((720, 1280, 3), 50, dtype=np.uint8)

    for mp in model_paths:
        mp = Path(mp)
        if not mp.is_file():
            continue
        det = TrackNetDetector(model_path=str(mp), device="cpu", force_grayscale=True)
        if not det.use_onnx and det.model is None:
            continue

        # Full frame 640x360
        full_times = []
        for i in range(warmup + iters):
            t0 = time.perf_counter()
            det.process_3_frames(f0, f1, f2, orig_size=(1280, 720))
            ms = (time.perf_counter() - t0) * 1000.0
            if i >= warmup:
                full_times.append(ms)
        results.append(
            {
                "engine": mp.name,
                "mode": "full_640x360",
                "mean_ms": round(float(np.mean(full_times)), 2),
                "median_ms": round(float(np.median(full_times)), 2),
                "p95_ms": round(float(np.percentile(full_times, 95)), 2),
                "fps_equiv": round(1000.0 / max(1e-6, float(np.mean(full_times))), 2),
            }
        )

        # Native 256x256 ROI crop inside TrackNetDetector
        roi_times = []
        for i in range(warmup + iters):
            t0 = time.perf_counter()
            det.process_3_frames(f0, f1, f2, roi_center=(640, 360), orig_size=(1280, 720))
            ms = (time.perf_counter() - t0) * 1000.0
            if i >= warmup:
                roi_times.append(ms)
        results.append(
            {
                "engine": mp.name,
                "mode": "roi_crop_256x256",
                "mean_ms": round(float(np.mean(roi_times)), 2),
                "median_ms": round(float(np.median(roi_times)), 2),
                "p95_ms": round(float(np.percentile(roi_times, 95)), 2),
                "fps_equiv": round(1000.0 / max(1e-6, float(np.mean(roi_times))), 2),
            }
        )

        # Simulated 384x216 crop -> 640x360 resize + full TrackNet pass (Stage 6 Ext A cost)
        ext_a_times = []
        for i in range(warmup + iters):
            t0 = time.perf_counter()
            c0 = cv2.resize(f0[252:468, 448:832], (640, 360))
            c1 = cv2.resize(f1[252:468, 448:832], (640, 360))
            c2 = cv2.resize(f2[252:468, 448:832], (640, 360))
            det.process_3_frames(c0, c1, c2, orig_size=(384, 216))
            ms = (time.perf_counter() - t0) * 1000.0
            if i >= warmup:
                ext_a_times.append(ms)
        results.append(
            {
                "engine": mp.name,
                "mode": "roi_384x216_to_640x360",
                "mean_ms": round(float(np.mean(ext_a_times)), 2),
                "median_ms": round(float(np.median(ext_a_times)), 2),
                "p95_ms": round(float(np.percentile(ext_a_times, 95)), 2),
                "fps_equiv": round(1000.0 / max(1e-6, float(np.mean(ext_a_times))), 2),
            }
        )
    return results


def _default_models() -> List[Path]:
    models_dir = PROJECT_ROOT / "models"
    names = [
        "tracknet_full.onnx",
        "tracknet_full_int8.onnx",
        "tracknet_mono.onnx",
        "tracknet_mono_int8.onnx",
    ]
    return [models_dir / n for n in names if (models_dir / n).is_file()]


def main():
    parser = argparse.ArgumentParser(description="Stage 2 detector comparison & CPU latency benchmark.")
    parser.add_argument("--bench-latency", action="store_true", help="Run CPU latency benchmark on available models")
    parser.add_argument("--bench-warmup", type=int, default=2, help="Warmup iterations for latency benchmark")
    parser.add_argument("--bench-iters", type=int, default=6, help="Timed iterations for latency benchmark")
    parser.add_argument("--video", default=None, help="Isolated validation video path")
    parser.add_argument("--timestamp-csv", default=None, help="Optional paired timestamp CSV")
    parser.add_argument("--gt-csv", default=None, help="100% human-annotated 9-column ground-truth CSV")
    parser.add_argument("--models", nargs="*", default=None, help="Model paths (.onnx or .pt) to compare")
    parser.add_argument("--include-mono", action="store_true", help="Include MonoBallTracker v2 in comparison")
    parser.add_argument("--strides", default="dynamic", help="Comma-separated stride modes, e.g. 'dynamic,1'")
    parser.add_argument("--match-radius", type=float, default=10.0, help="TP pixel match radius (default 10 px)")
    parser.add_argument("--conf-threshold", type=int, default=100, help="TrackNet confidence threshold (0-255)")
    parser.add_argument("--device", default="cpu", help="Inference device ('cpu' or 'cuda')")
    parser.add_argument("--output-json", default=None, help="Optional JSON report output path")
    args = parser.parse_args()

    model_paths = [Path(m) for m in args.models] if args.models else _default_models()
    report: Dict = {}

    if args.bench_latency:
        lat_rows = benchmark_cpu_latency(model_paths, warmup=args.bench_warmup, iters=args.bench_iters)
        report["latency_benchmark"] = lat_rows
        print("\n=== CPU Latency Benchmark ===")
        for r in lat_rows:
            print(
                f"  {r['engine']:<26} | {r['mode']:<22} | mean={r['mean_ms']:>7} ms | "
                f"median={r['median_ms']:>7} ms | p95={r['p95_ms']:>7} ms | {r['fps_equiv']} FPS"
            )

    if args.video and args.gt_csv:
        gt_rows = load_annotation_csv(Path(args.gt_csv))
        strides = [s.strip() for s in args.strides.split(",") if s.strip()]
        eval_rows: List[Dict] = []

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            if args.include_mono:
                out_csv = tmp_root / "mono_v2.csv"
                run_offline_inference(
                    video_path=args.video,
                    output_csv=str(out_csv),
                    timestamp_csv=args.timestamp_csv,
                    detector_engine="mono",
                )
                preds = load_detection_csv_predictions(out_csv)
                m = evaluate_predictions_against_gt(gt_rows, preds, match_radius=args.match_radius)
                m["detector"] = "MonoBallTracker_v2"
                m["stride"] = "native_dt"
                eval_rows.append(m)

            for mp in model_paths:
                for st in strides:
                    out_csv = tmp_root / f"{mp.stem}_{st.replace(':', '_')}.csv"
                    run_offline_inference(
                        video_path=args.video,
                        output_csv=str(out_csv),
                        timestamp_csv=args.timestamp_csv,
                        model_path=str(mp),
                        device=args.device,
                        conf_threshold=args.conf_threshold,
                        stride_mode=st,
                        force_grayscale=True,
                    )
                    preds = load_detection_csv_predictions(out_csv)
                    m = evaluate_predictions_against_gt(gt_rows, preds, match_radius=args.match_radius)
                    m["detector"] = mp.name
                    m["stride"] = st
                    eval_rows.append(m)

        report["accuracy_evaluation"] = eval_rows
        print(f"\n=== Independent GT Evaluation (match_radius={args.match_radius}px) ===")
        for r in eval_rows:
            err_str = f"{r['mean_err_px']:.2f}px" if r["mean_err_px"] is not None else "N/A"
            rmse_str = f"{r['rmse_px']:.2f}px" if r["rmse_px"] is not None else "N/A"
            print(
                f"  {r['detector']:<26} | stride={r['stride']:<9} | "
                f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} | "
                f"MeanErr={err_str} RMSE={rmse_str} | unreadable={r['unreadable_excluded']}"
            )

    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, mode="w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n[evaluate] JSON report saved to {out_p}")


if __name__ == "__main__":
    main()
