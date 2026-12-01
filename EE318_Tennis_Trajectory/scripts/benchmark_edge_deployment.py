#!/usr/bin/env python3
"""
Reusable edge-deployment micro-benchmark & same-weight ONNX validation script.

Supports four independent, reproducible measurements on the target CPU host:
  1. --bench-models: Same-weight FP32 vs INT8 ONNX latency (640x360 & 256x256 ROI).
  2. --bench-threads: ONNX Runtime intra_op_num_threads sweep (1, 2, 4, 8; inter_op=1).
  3. --bench-web: On/off CPU overhead comparison of a 120 FPS MonoBallTracker loop
     without vs with the offline web_ui server (explicitly recording web_mode &
     whether MJPEG video streaming is included).
  4. --eval-val-int8: Same-weight FP32 vs INT8 evaluation on public grayscale
     labels_val.csv (full 2,288 samples when --max-samples 0, or evenly strided
     smoke subset when --max-samples > 0).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parent.parent
REPO_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.mono_tracker import MonoBallTracker  # noqa: E402
from TrackNet_Training.datasets import load_label_rows, to_grayscale_3ch  # noqa: E402
from TrackNet_Training.general import postprocess  # noqa: E402


DEFAULT_FP32_ONNX = REPO_ROOT / "TrackNet_Training" / "exps" / "public_gray_base" / "tracknet_public_gray.onnx"
DEFAULT_INT8_ONNX = REPO_ROOT / "TrackNet_Training" / "exps" / "public_gray_base" / "tracknet_public_gray_int8.onnx"
DEFAULT_VAL_DIR = REPO_ROOT / "TrackNet_Training" / "datasets" / "trackNet_public_gray"
DEFAULT_WEB_SCRIPT = PROJECT_ROOT / "web_ui" / "start_web.py"


def _file_size_mib(path: Path) -> float:
    return round(path.stat().st_size / (1024.0 * 1024.0), 2)


def _summarize_ms(samples_ms: Sequence[float]) -> Dict[str, float]:
    vals = sorted(float(x) for x in samples_ms)
    if not vals:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    p95_idx = min(len(vals) - 1, max(0, int(math.ceil(0.95 * len(vals))) - 1))
    return {
        "mean_ms": round(statistics.mean(vals), 2),
        "median_ms": round(statistics.median(vals), 2),
        "p95_ms": round(vals[p95_idx], 2),
        "min_ms": round(vals[0], 2),
        "max_ms": round(vals[-1], 2),
    }


def _make_ort_session(model_path: Path, intra_threads: int, inter_threads: int = 1) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(intra_threads)
    opts.inter_op_num_threads = int(inter_threads)
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _bench_single_session(
    session: ort.InferenceSession,
    height: int,
    width: int,
    warmup: int,
    runs: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    inp_name = session.get_inputs()[0].name
    inp = rng.random((1, 9, height, width), dtype=np.float32)

    for _ in range(max(0, warmup)):
        session.run(None, {inp_name: inp})

    lat_ms: List[float] = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        session.run(None, {inp_name: inp})
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    stats = _summarize_ms(lat_ms)
    stats["input_shape"] = [1, 9, height, width]
    stats["warmup"] = warmup
    stats["runs"] = runs
    return stats


def run_model_benchmarks(
    fp32_path: Path,
    int8_path: Path,
    warmup: int,
    runs: int,
    intra_threads: int = 4,
) -> Dict[str, Any]:
    """Measure same-weight FP32 vs INT8 ONNX latency across full-frame and 256x256 ROI."""
    results: Dict[str, Any] = {
        "intra_op_num_threads": intra_threads,
        "inter_op_num_threads": 1,
        "provider": "CPUExecutionProvider",
        "models": [],
    }
    for label, mpath in [("tracknet_public_gray_fp32", fp32_path), ("tracknet_public_gray_int8", int8_path)]:
        if not mpath.exists():
            raise FileNotFoundError(f"ONNX model not found: {mpath}")
        sess = _make_ort_session(mpath, intra_threads=intra_threads, inter_threads=1)
        full_stats = _bench_single_session(sess, 360, 640, warmup=warmup, runs=runs)
        roi_stats = _bench_single_session(sess, 256, 256, warmup=warmup, runs=runs)
        speedup = round(full_stats["mean_ms"] / max(1e-6, roi_stats["mean_ms"]), 2)
        results["models"].append(
            {
                "name": label,
                "path": str(mpath.relative_to(REPO_ROOT)) if mpath.is_relative_to(REPO_ROOT) else str(mpath),
                "size_mb": _file_size_mib(mpath),
                "full_640x360": full_stats,
                "roi_256x256": roi_stats,
                "roi_speedup_vs_full": speedup,
            }
        )
    fp32_size = results["models"][0]["size_mb"]
    int8_size = results["models"][1]["size_mb"]
    results["int8_size_reduction_pct"] = round((1.0 - int8_size / max(1e-6, fp32_size)) * 100.0, 1)
    return results


def run_thread_sweep(
    fp32_path: Path,
    thread_counts: Sequence[int],
    warmup: int,
    runs: int,
) -> Dict[str, Any]:
    """Sweep ONNX Runtime intra_op_num_threads (without OS CPU affinity pinning)."""
    rows: List[Dict[str, Any]] = []
    for n_threads in thread_counts:
        sess = _make_ort_session(fp32_path, intra_threads=n_threads, inter_threads=1)
        stats = _bench_single_session(sess, 256, 256, warmup=warmup, runs=runs)
        rows.append({"intra_op_num_threads": int(n_threads), "inter_op_num_threads": 1, **stats})
    return {
        "model": fp32_path.name,
        "input_shape": [1, 9, 256, 256],
        "cpu_count": os.cpu_count(),
        "os_affinity_pinning": False,
        "rows": rows,
    }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_paced_mono_loop(duration_s: float = 5.0, fps: int = 120, poll_url: Optional[str] = None) -> Dict[str, Any]:
    """Run a paced MonoBallTracker loop over synthetic 1280x720 grayscale frames."""
    tracker = MonoBallTracker()
    total_frames = max(1, int(round(duration_s * fps)))
    frame_interval = 1.0 / float(fps)

    # Pre-allocate two alternating synthetic 1280x720 frames to isolate tracker + web cost
    bg = np.full((720, 1280), 40, dtype=np.uint8)
    frames: List[np.ndarray] = []
    for i in range(60):
        img = bg.copy()
        cx = int(200 + i * 14) % 1200
        cy = int(360 + 180 * math.sin(i * 0.15))
        cv2.circle(img, (cx, cy), 10, 230, -1)
        frames.append(img)

    t_cpu_start = os.times()
    t_wall_start = time.perf_counter()
    next_deadline = t_wall_start
    poll_count = 0
    poll_every = max(1, fps // 30)

    for idx in range(total_frames):
        tracker.process_frame(frames[idx % len(frames)], dt=frame_interval)
        if poll_url and (idx % poll_every == 0):
            try:
                with urllib.request.urlopen(poll_url, timeout=0.2) as resp:
                    resp.read(256)
                poll_count += 1
            except Exception:
                pass
        next_deadline += frame_interval
        remain = next_deadline - time.perf_counter()
        if remain > 0:
            time.sleep(remain)

    t_wall_end = time.perf_counter()
    t_cpu_end = os.times()
    wall_s = max(1e-6, t_wall_end - t_wall_start)
    cpu_s = (t_cpu_end.user - t_cpu_start.user) + (t_cpu_end.system - t_cpu_start.system)
    return {
        "frames": total_frames,
        "target_fps": fps,
        "wall_s": round(wall_s, 3),
        "achieved_fps": round(total_frames / wall_s, 2),
        "tracker_cpu_s": round(cpu_s, 4),
        "tracker_cpu_pct": round((cpu_s / wall_s) * 100.0, 2),
        "http_polls": poll_count,
    }


def _detect_web_mode() -> str:
    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
        return "fastapi_ws"
    except ImportError:
        return "stdlib_http"


def run_web_overhead_benchmark(duration_s: float = 5.0) -> Dict[str, Any]:
    """Compare CPU usage of a paced 120 FPS MonoBallTracker loop with Web server off vs on."""
    baseline = _run_paced_mono_loop(duration_s=duration_s, fps=120, poll_url=None)

    port = _find_free_port()
    web_mode = _detect_web_mode()
    proc = subprocess.Popen(
        [sys.executable, str(DEFAULT_WEB_SCRIPT), "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd=str(REPO_ROOT),
    )

    base_url = f"http://127.0.0.1:{port}/index.html"
    ready = False
    for _ in range(40):
        try:
            with urllib.request.urlopen(base_url, timeout=0.25) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.1)

    with_web_loop: Dict[str, Any] = {}
    server_cpu_s = 0.0
    try:
        if not ready:
            raise RuntimeError(f"Web UI server failed to become ready on port {port}")
        with_web_loop = _run_paced_mono_loop(duration_s=duration_s, fps=120, poll_url=base_url)
    finally:
        proc.send_signal(signal.SIGINT)
        try:
            _, _, rusage = os.wait4(proc.pid, 0)
            server_cpu_s = float(rusage.ru_utime + rusage.ru_stime)
        except Exception:
            proc.kill()
            _, _, rusage = os.wait4(proc.pid, 0)
            server_cpu_s = float(rusage.ru_utime + rusage.ru_stime)

    wall_on = max(1e-6, with_web_loop["wall_s"])
    server_cpu_pct = round((server_cpu_s / wall_on) * 100.0, 2)
    total_on_pct = round(with_web_loop["tracker_cpu_pct"] + server_cpu_pct, 2)
    delta_pct = round(total_on_pct - baseline["tracker_cpu_pct"], 2)

    return {
        "web_mode": web_mode,
        "includes_mjpeg_video_stream": False,
        "poll_rate_hz": 30,
        "note": (
            "Measures 120 FPS MonoBallTracker host CPU% without vs with offline web_ui "
            "(1x logical CPU core = 100%; excludes MJPEG camera frame encoding)."
        ),
        "baseline_off": baseline,
        "with_web_on": {
            **with_web_loop,
            "server_cpu_s": round(server_cpu_s, 4),
            "server_cpu_pct": server_cpu_pct,
            "combined_cpu_pct": total_on_pct,
        },
        "delta_cpu_pct": delta_pct,
    }


def _prepare_val_input(val_dir: Path, row: Dict[str, str]) -> np.ndarray:
    imgs: List[np.ndarray] = []
    for key in ("path1", "path2", "path3"):
        img_path = val_dir / row[key]
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Missing validation frame: {img_path}")
        if img.shape[:2] != (360, 640):
            img = cv2.resize(img, (640, 360))
        img = to_grayscale_3ch(img)
        imgs.append(img)
    stacked = np.concatenate(imgs, axis=2).astype(np.float32) / 255.0
    chw = np.rollaxis(stacked, 2, 0)
    return np.expand_dims(chw, axis=0)


def _eval_single_onnx_on_rows(
    session: ort.InferenceSession,
    val_dir: Path,
    rows: Sequence[Dict[str, str]],
    min_dist: float = 5.0,
    conf_threshold: float = 100.0,
) -> Tuple[Dict[str, Any], List[Optional[Tuple[float, float]]]]:
    inp_name = session.get_inputs()[0].name
    tp = fp = tn = fn = 0
    tp_errors: List[float] = []
    coords: List[Optional[Tuple[float, float]]] = []

    t0 = time.perf_counter()
    for row in rows:
        inp = _prepare_val_input(val_dir, row)
        out = session.run(None, {inp_name: inp})[0]
        output = out.argmax(axis=1)
        x_pred, y_pred = postprocess(output[0], scale=2, conf_threshold=conf_threshold, method="peak")
        coords.append((x_pred, y_pred) if x_pred is not None else None)

        x_gt = float(row["x"])
        y_gt = float(row["y"])
        vis = int(row["vis"])
        has_valid_gt = vis != 0 and math.isfinite(x_gt) and math.isfinite(y_gt) and x_gt >= 0.0 and y_gt >= 0.0

        if x_pred is not None and y_pred is not None:
            if has_valid_gt:
                dst = math.hypot(x_pred - x_gt, y_pred - y_gt)
                if dst < min_dist:
                    tp += 1
                    tp_errors.append(dst)
                else:
                    fp += 1
            else:
                fp += 1
        else:
            if has_valid_gt:
                fn += 1
            else:
                tn += 1

    elapsed_s = time.perf_counter() - t0
    eps = 1e-15
    precision = tp / (tp + fp + eps) if (tp + fp) > 0 else 0.0
    pos_gt = sum(
        1
        for r in rows
        if int(r["vis"]) != 0 and math.isfinite(float(r["x"])) and math.isfinite(float(r["y"])) and float(r["x"]) >= 0.0 and float(r["y"]) >= 0.0
    )
    recall = tp / (pos_gt + eps) if pos_gt > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall + eps)) if (precision + recall) > 0 else 0.0

    return (
        {
            "samples": len(rows),
            "pos_gt": pos_gt,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "mean_tp_err_px": round(float(np.mean(tp_errors)), 2) if tp_errors else None,
            "elapsed_s": round(elapsed_s, 2),
        },
        coords,
    )


def run_int8_val_eval(
    fp32_path: Path,
    int8_path: Path,
    val_dir: Path,
    max_samples: int = 0,
    intra_threads: int = 4,
) -> Dict[str, Any]:
    """Evaluate same-weight FP32 and INT8 ONNX on grayscale labels_val.csv."""
    csv_path = val_dir / "labels_val.csv"
    all_rows = load_label_rows(csv_path)
    total_available = len(all_rows)
    if max_samples > 0 and max_samples < total_available:
        indices = np.linspace(0, total_available - 1, num=max_samples, dtype=int).tolist()
        selected_rows = [all_rows[i] for i in indices]
        is_full = False
    else:
        selected_rows = all_rows
        is_full = True

    fp32_sess = _make_ort_session(fp32_path, intra_threads=intra_threads, inter_threads=1)
    int8_sess = _make_ort_session(int8_path, intra_threads=intra_threads, inter_threads=1)

    fp32_metrics, fp32_coords = _eval_single_onnx_on_rows(fp32_sess, val_dir, selected_rows)
    int8_metrics, int8_coords = _eval_single_onnx_on_rows(int8_sess, val_dir, selected_rows)

    both_valid_dists: List[float] = []
    exact_matches = 0
    for c_fp, c_in in zip(fp32_coords, int8_coords):
        if c_fp is None and c_in is None:
            exact_matches += 1
        elif c_fp is not None and c_in is not None:
            d = math.hypot(c_fp[0] - c_in[0], c_fp[1] - c_in[1])
            both_valid_dists.append(d)
            if d < 1e-6:
                exact_matches += 1

    return {
        "dataset_csv": str(csv_path.relative_to(REPO_ROOT)) if csv_path.is_relative_to(REPO_ROOT) else str(csv_path),
        "total_val_samples": total_available,
        "evaluated_samples": len(selected_rows),
        "is_full_validation": is_full,
        "subset_note": "full 2,288-sample validation set" if is_full else f"evenly strided {len(selected_rows)}-sample smoke subset (NOT full-val F1)",
        "fp32": fp32_metrics,
        "int8": int8_metrics,
        "fp32_vs_int8_agreement": {
            "exact_status_or_coord_matches": exact_matches,
            "both_detected_count": len(both_valid_dists),
            "mean_coord_diff_px": round(float(np.mean(both_valid_dists)), 3) if both_valid_dists else None,
            "max_coord_diff_px": round(float(np.max(both_valid_dists)), 3) if both_valid_dists else None,
        },
    }


def _render_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Edge Deployment Micro-Benchmarks & Same-Weight Verification",
        "",
        f"- **Platform**: `{report['platform']}` (CPU logical cores: `{report['cpu_count']}`)",
        f"- **ONNX Runtime Providers**: `{report['ort_providers']}`",
        "",
    ]

    if "models" in report:
        m = report["models"]
        lines.extend([
            "## 1. Same-Weight FP32 vs INT8 ONNX Latency (`tracknet_public_gray*`)",
            "",
            f"- Thread config: `intra_op_num_threads={m['intra_op_num_threads']}, inter_op_num_threads={m['inter_op_num_threads']}`, Provider: `{m['provider']}`",
            f"- INT8 file-size reduction: **`-{m['int8_size_reduction_pct']}%`** (`{m['models'][0]['size_mb']} MiB -> {m['models'][1]['size_mb']} MiB`)",
            "",
            "| Model | Size (MiB) | `640×360` Mean (ms) | `640×360` Median (ms) | `256×256` ROI Mean (ms) | `256×256` ROI Median (ms) | ROI Speedup |",
            "|:---|---:|---:|---:|---:|---:|---:|",
        ])
        for row in m["models"]:
            lines.append(
                f"| `{row['name']}` | {row['size_mb']:.2f} | {row['full_640x360']['mean_ms']:.2f} | "
                f"{row['full_640x360']['median_ms']:.2f} | {row['roi_256x256']['mean_ms']:.2f} | "
                f"{row['roi_256x256']['median_ms']:.2f} | **{row['roi_speedup_vs_full']:.2f}×** |"
            )
        lines.append("")

    if "threads" in report:
        t = report["threads"]
        lines.extend([
            "## 2. ONNX Runtime `intra_op_num_threads` Sweep (`256×256` ROI, No OS Affinity Pinning)",
            "",
            "| `intra_op_num_threads` | `inter_op_num_threads` | Mean (ms) | Median (ms) | P95 (ms) |",
            "|---:|---:|---:|---:|---:|",
        ])
        for row in t["rows"]:
            lines.append(
                f"| {row['intra_op_num_threads']} | {row['inter_op_num_threads']} | "
                f"{row['mean_ms']:.2f} | {row['median_ms']:.2f} | {row['p95_ms']:.2f} |"
            )
        lines.append("")

    if "web_overhead" in report:
        w = report["web_overhead"]
        b = w["baseline_off"]
        on = w["with_web_on"]
        lines.extend([
            "## 3. Offline Web Console Host CPU Overhead (`MonoBallTracker` @ 120 FPS Paced Loop)",
            "",
            f"- Web backend mode: **`{w['web_mode']}`** | Includes MJPEG video stream: **`{w['includes_mjpeg_video_stream']}`** | Poll rate: `{w['poll_rate_hz']} Hz`",
            f"- Note: `{w['note']}`",
            "",
            "| Condition | Achieved Loop FPS | Tracker CPU (%) | Web Server CPU (%) | Combined CPU (%) | Delta vs Off |",
            "|:---|---:|---:|---:|---:|---:|",
            f"| **Web Off (Baseline)** | {b['achieved_fps']:.2f} | {b['tracker_cpu_pct']:.2f}% | 0.00% | {b['tracker_cpu_pct']:.2f}% | — |",
            f"| **Web On (`{w['web_mode']}`)** | {on['achieved_fps']:.2f} | {on['tracker_cpu_pct']:.2f}% | {on['server_cpu_pct']:.2f}% | {on['combined_cpu_pct']:.2f}% | **`{w['delta_cpu_pct']:+.2f}%`** |",
            "",
        ])

    if "val_int8" in report:
        v = report["val_int8"]
        fp32 = v["fp32"]
        int8 = v["int8"]
        ag = v["fp32_vs_int8_agreement"]
        lines.extend([
            "## 4. Same-Weight FP32 vs INT8 Validation Check (`trackNet_public_gray/labels_val.csv`)",
            "",
            f"- Scope: **`{v['subset_note']}`** (`{v['evaluated_samples']} / {v['total_val_samples']}` rows)",
            "",
            "| Model | Samples | TP | FP | TN | FN | Precision | Recall | F1 | Mean TP Err (px) |",
            "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| `tracknet_public_gray.onnx` (FP32) | {fp32['samples']} | {fp32['tp']} | {fp32['fp']} | {fp32['tn']} | {fp32['fn']} | {fp32['precision']:.4f} | {fp32['recall']:.4f} | {fp32['f1']:.4f} | {fp32['mean_tp_err_px']} |",
            f"| `tracknet_public_gray_int8.onnx` (INT8) | {int8['samples']} | {int8['tp']} | {int8['fp']} | {int8['tn']} | {int8['fn']} | {int8['precision']:.4f} | {int8['recall']:.4f} | {int8['f1']:.4f} | {int8['mean_tp_err_px']} |",
            "",
            f"- FP32 vs INT8 peak agreement: `{ag['exact_status_or_coord_matches']} / {v['evaluated_samples']}` exact matches; mean diff `{ag['mean_coord_diff_px']} px`, max diff `{ag['max_coord_diff_px']} px`.",
            "",
        ])

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="EE318 Edge Deployment Micro-Benchmarks")
    parser.add_argument("--bench-models", action="store_true", help="Benchmark same-weight FP32 vs INT8 ONNX latency")
    parser.add_argument("--bench-threads", action="store_true", help="Sweep ONNX Runtime intra_op_num_threads (1,2,4,8)")
    parser.add_argument("--bench-web", action="store_true", help="Benchmark 120 FPS MonoBallTracker CPU% with Web off vs on")
    parser.add_argument("--eval-val-int8", action="store_true", help="Evaluate same-weight FP32 & INT8 on grayscale labels_val.csv")
    parser.add_argument("--fp32-onnx", type=Path, default=DEFAULT_FP32_ONNX)
    parser.add_argument("--int8-onnx", type=Path, default=DEFAULT_INT8_ONNX)
    parser.add_argument("--val-dir", type=Path, default=DEFAULT_VAL_DIR)
    parser.add_argument("--max-samples", type=int, default=0, help="0 = full 2,288 validation set; >0 = evenly strided smoke subset")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=8)
    parser.add_argument("--web-duration", type=float, default=5.0)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "docs" / "results_summary")
    args = parser.parse_args()

    if not any([args.bench_models, args.bench_threads, args.bench_web, args.eval_val_int8]):
        parser.error("Specify at least one benchmark flag (--bench-models, --bench-threads, --bench-web, --eval-val-int8)")

    report: Dict[str, Any] = {
        "platform": f"{os.uname().sysname} {os.uname().machine}",
        "cpu_count": os.cpu_count(),
        "ort_providers": ort.get_available_providers(),
    }

    if args.bench_models:
        print("[1/4] Running same-weight FP32 vs INT8 latency benchmark...")
        report["models"] = run_model_benchmarks(args.fp32_onnx, args.int8_onnx, warmup=args.warmup, runs=args.runs)

    if args.bench_threads:
        print("[2/4] Running ONNX intra_op_num_threads sweep (1, 2, 4, 8)...")
        report["threads"] = run_thread_sweep(args.fp32_onnx, [1, 2, 4, 8], warmup=args.warmup, runs=args.runs)

    if args.bench_web:
        print(f"[3/4] Running {args.web_duration:.1f}s 120 FPS MonoBallTracker Web on/off CPU overhead test...")
        report["web_overhead"] = run_web_overhead_benchmark(duration_s=args.web_duration)

    if args.eval_val_int8:
        print(f"[4/4] Evaluating FP32 vs INT8 ONNX on validation CSV (max_samples={args.max_samples})...")
        report["val_int8"] = run_int8_val_eval(
            args.fp32_onnx, args.int8_onnx, args.val_dir, max_samples=args.max_samples
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "edge_deployment_benchmarks.json"
    md_path = args.output_dir / "edge_deployment_benchmarks.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = _render_markdown(report)
    md_path.write_text(md_text, encoding="utf-8")

    print(f"\nSaved:\n  - {json_path}\n  - {md_path}\n")
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
