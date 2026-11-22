"""
Stage 4 Offline Trajectory Fitting & Simulation Benchmark CLI.

Usage:
  1. Run comprehensive Stage 4 simulation benchmark:
     python scripts/fit_trajectory_offline.py --mode benchmark [--output-json data/stage4_benchmark.json]

  2. Fit a Stage 2 standard 7-column detection CSV with calibrated camera:
     python scripts/fit_trajectory_offline.py --mode fit --csv data/session_detections.csv \
         [--config-dir EE318_Tennis_Trajectory/config] [--min-conf 100] \
         [--diagnose-gravity --anchor-time 0.92]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Ensure EE318_Tennis_Trajectory is importable regardless of working directory
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.calibration_manager import CalibrationManager
from src.camera_geometry import CameraModel
from src.trajectory_fitter import GravityTrajectoryFitter
from src.trajectory_simulator import (
    ProjectileTruth,
    create_standard_court_cameras,
    simulate_monocular_trajectory,
)


def run_stage4_simulation_benchmark(
    num_trials: int = 30,
    fps: float = 30.0,
) -> Dict[str, Any]:
    """
    Execute the complete Stage 4 simulation benchmark covering:
      1. Noise-free multi-viewpoint accuracy (acceptance gate: < 1 mm)
      2. Observation duration convergence sweep
      3. Pixel noise sweep (acceptance gate: explainable monotonic error growth)
      4. Frame dropout robustness sweep
      5. Timestamp jitter sensitivity sweep
      6. Step 6 gravity diagnostic calibration-error detection
    """
    fitter = GravityTrajectoryFitter()
    cameras = create_standard_court_cameras(with_distortion=True)
    truth = ProjectileTruth(
        p0_world=np.array([0.2, 1.35, 0.4]),
        v0_world=np.array([1.8, 3.8, 4.2]),
        t0=0.0,
        gravity=9.81,
        ground_y=0.0,
    )
    true_land = truth.landing_point()
    true_t_land = truth.landing_time()
    assert true_land is not None and true_t_land is not None

    report: Dict[str, Any] = {
        "truth": {
            "p0_world": truth.p0_world.tolist(),
            "v0_world": truth.v0_world.tolist(),
            "landing_point": true_land.tolist(),
            "landing_time_s": float(true_t_land),
        },
        "fps": fps,
        "num_trials": num_trials,
    }

    # 1. Noise-free multi-viewpoint accuracy
    vp_results: Dict[str, Any] = {}
    for name, cam in cameras.items():
        sim = simulate_monocular_trajectory(truth, cam, fps=fps, pixel_noise_std=0.0)
        res = fitter.fit_from_rays(sim.rays, camera_model=cam)
        err_mm = (
            float(np.linalg.norm(res.landing_point[[0, 2]] - true_land[[0, 2]]) * 1000.0)
            if res.success and res.landing_point is not None
            else None
        )
        vp_results[name] = {
            "success": res.success,
            "status": res.status,
            "num_valid": res.num_valid_observations,
            "landing_error_mm": err_mm,
            "reproj_rmse_px": res.reproj_rmse_px,
            "cond_jacobian": res.condition_number_jacobian,
        }
    report["noise_free_viewpoints"] = vp_results

    # 2. Observation duration sweep (under 1.0 px noise, side_elevated camera)
    cam_ref = cameras["side_elevated"]
    dur_results: List[Dict[str, Any]] = []
    for dur in [0.30, 0.45, 0.60, 0.75, 0.90]:
        errs_cm = []
        stds_cm = []
        successes = 0
        for trial in range(num_trials):
            sim = simulate_monocular_trajectory(
                truth,
                cam_ref,
                fps=fps,
                duration_s=dur,
                pixel_noise_std=1.0,
                rng_seed=1000 + trial,
            )
            res = fitter.fit_from_rays(sim.rays, camera_model=cam_ref)
            if res.success and res.landing_point is not None and res.landing_std_m is not None:
                successes += 1
                errs_cm.append(
                    float(np.linalg.norm(res.landing_point[[0, 2]] - true_land[[0, 2]]) * 100.0)
                )
                stds_cm.append(float(res.landing_std_m * 100.0))
        dur_results.append(
            {
                "duration_s": dur,
                "success_rate": successes / num_trials,
                "median_error_cm": float(np.median(errs_cm)) if errs_cm else None,
                "mean_error_cm": float(np.mean(errs_cm)) if errs_cm else None,
                "mean_predicted_std_cm": float(np.mean(stds_cm)) if stds_cm else None,
            }
        )
    report["duration_sweep_1px"] = dur_results

    # 3. Pixel noise sweep
    noise_results: List[Dict[str, Any]] = []
    for sigma_px in [0.0, 0.5, 1.0, 2.0, 4.0]:
        errs_cm = []
        reproj_vals = []
        successes = 0
        for trial in range(num_trials):
            sim = simulate_monocular_trajectory(
                truth,
                cam_ref,
                fps=fps,
                pixel_noise_std=sigma_px,
                rng_seed=2000 + trial,
            )
            res = fitter.fit_from_rays(sim.rays, camera_model=cam_ref)
            if res.success and res.landing_point is not None:
                successes += 1
                errs_cm.append(
                    float(np.linalg.norm(res.landing_point[[0, 2]] - true_land[[0, 2]]) * 100.0)
                )
                if res.reproj_rmse_px is not None:
                    reproj_vals.append(res.reproj_rmse_px)
        noise_results.append(
            {
                "pixel_noise_std_px": sigma_px,
                "success_rate": successes / num_trials,
                "median_error_cm": float(np.median(errs_cm)) if errs_cm else None,
                "mean_error_cm": float(np.mean(errs_cm)) if errs_cm else None,
                "p90_error_cm": float(np.percentile(errs_cm, 90)) if errs_cm else None,
                "mean_reproj_rmse_px": float(np.mean(reproj_vals)) if reproj_vals else None,
            }
        )
    report["pixel_noise_sweep"] = noise_results

    # 4. Dropout robustness sweep (at 1.0 px noise)
    dropout_results: List[Dict[str, Any]] = []
    for drop_rate in [0.0, 0.2, 0.4]:
        errs_cm = []
        successes = 0
        for trial in range(num_trials):
            sim = simulate_monocular_trajectory(
                truth,
                cam_ref,
                fps=fps,
                pixel_noise_std=1.0,
                dropout_rate=drop_rate,
                rng_seed=3000 + trial,
            )
            res = fitter.fit_from_rays(sim.rays, camera_model=cam_ref)
            if res.success and res.landing_point is not None:
                successes += 1
                errs_cm.append(
                    float(np.linalg.norm(res.landing_point[[0, 2]] - true_land[[0, 2]]) * 100.0)
                )
        dropout_results.append(
            {
                "dropout_rate": drop_rate,
                "success_rate": successes / num_trials,
                "median_error_cm": float(np.median(errs_cm)) if errs_cm else None,
            }
        )
    report["dropout_sweep_1px"] = dropout_results

    # 5. Timestamp jitter sweep (0 px noise, pure timing error)
    jitter_results: List[Dict[str, Any]] = []
    for jitter_ms in [0.0, 0.5, 1.0, 2.0, 5.0]:
        errs_cm = []
        successes = 0
        for trial in range(num_trials):
            sim = simulate_monocular_trajectory(
                truth,
                cam_ref,
                fps=fps,
                pixel_noise_std=0.0,
                timestamp_jitter_std=jitter_ms / 1000.0,
                rng_seed=4000 + trial,
            )
            res = fitter.fit_from_rays(sim.rays, camera_model=cam_ref)
            if res.success and res.landing_point is not None:
                successes += 1
                errs_cm.append(
                    float(np.linalg.norm(res.landing_point[[0, 2]] - true_land[[0, 2]]) * 100.0)
                )
        jitter_results.append(
            {
                "timestamp_jitter_ms": jitter_ms,
                "success_rate": successes / num_trials,
                "median_error_cm": float(np.median(errs_cm)) if errs_cm else None,
            }
        )
    report["timestamp_jitter_sweep"] = jitter_results

    # 6. Step 6 Gravity diagnostic check (nominal vs +10% clock drift)
    sim_clean = simulate_monocular_trajectory(truth, cam_ref, fps=fps, pixel_noise_std=0.0)
    diag_nominal = fitter.fit_gravity_diagnostic(
        sim_clean.rays,
        camera_model=cam_ref,
        anchor_time=true_t_land,
        anchor_y=0.0,
    )
    diag_clock_err = fitter.fit_gravity_diagnostic_from_pixels(
        timestamps=sim_clean.valid_timestamps * 0.90,
        pixels_uv=sim_clean.valid_pixels,
        camera_model=cam_ref,
        anchor_time=true_t_land * 0.90,
        anchor_y=0.0,
    )
    report["gravity_diagnostic"] = {
        "nominal": diag_nominal.to_dict(),
        "clock_scale_0.90x": diag_clock_err.to_dict(),
    }

    return report


def run_csv_fit_mode(args: argparse.Namespace) -> int:
    mgr = CalibrationManager(config_dir=args.config_dir)
    camera = CameraModel.from_calibration_manager(mgr)
    fitter = GravityTrajectoryFitter(gravity=args.gravity, ground_y=args.ground_y)

    time_window = None
    if args.t_start is not None or args.t_end is not None:
        t0 = -float("inf") if args.t_start is None else float(args.t_start)
        t1 = float("inf") if args.t_end is None else float(args.t_end)
        time_window = (t0, t1)

    res = fitter.fit_from_csv(
        csv_path=args.csv,
        camera_model=camera,
        min_conf=args.min_conf,
        time_window=time_window,
    )
    output: Dict[str, Any] = {"trajectory_fit": res.to_dict()}

    if args.diagnose_gravity:
        # Read filtered detections for gravity diagnostic
        import csv as _csv

        ts_list = []
        uv_list = []
        with open(args.csv, "r", encoding="utf-8") as f:
            for row in _csv.DictReader(f):
                if (row.get("status") or "").strip().lower() not in ("", "detected"):
                    continue
                if not row.get("u") or not row.get("v") or not row.get("t"):
                    continue
                conf_val = float(row["conf"]) if row.get("conf") else 0.0
                if conf_val < args.min_conf:
                    continue
                t_val = float(row["t"])
                if time_window is not None and not (time_window[0] <= t_val <= time_window[1]):
                    continue
                ts_list.append(t_val)
                uv_list.append((float(row["u"]), float(row["v"])))

        known_xz = None
        if args.known_landing_x is not None and args.known_landing_z is not None:
            known_xz = (float(args.known_landing_x), float(args.known_landing_z))

        diag = fitter.fit_gravity_diagnostic_from_pixels(
            timestamps=np.asarray(ts_list, dtype=np.float64),
            pixels_uv=np.asarray(uv_list, dtype=np.float64),
            camera_model=camera,
            anchor_time=args.anchor_time,
            anchor_y=args.anchor_y,
            known_landing_xz=known_xz,
            ground_y=args.ground_y,
            gravity_ref=args.gravity,
        )
        output["gravity_diagnostic"] = diag.to_dict()

    print(json.dumps(output, indent=2, ensure_ascii=False))
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0 if res.success else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage 4: Monocular 3D Gravity-Constrained Trajectory Fitting & Simulation Benchmark"
    )
    parser.add_argument(
        "--mode",
        choices=["benchmark", "fit"],
        default="benchmark",
        help="Run simulation benchmark or fit a Stage 2 detection CSV.",
    )
    parser.add_argument("--csv", type=str, help="Input Stage 2 detection CSV (for --mode fit).")
    parser.add_argument(
        "--config-dir",
        type=str,
        default=str(PROJECT_ROOT / "config"),
        help="Calibration config directory containing camera_calib.json.",
    )
    parser.add_argument("--min-conf", type=float, default=100.0, help="Minimum detection confidence.")
    parser.add_argument("--t-start", type=float, default=None, help="Optional start time filter (s).")
    parser.add_argument("--t-end", type=float, default=None, help="Optional end time filter (s).")
    parser.add_argument("--gravity", type=float, default=9.81, help="Nominal gravity (m/s^2).")
    parser.add_argument("--ground-y", type=float, default=0.0, help="Ground plane Y_w (m).")
    parser.add_argument("--diagnose-gravity", action="store_true", help="Run Step 6 gravity diagnostic.")
    parser.add_argument("--anchor-time", type=float, default=None, help="Known anchor timestamp (s).")
    parser.add_argument("--anchor-y", type=float, default=0.0, help="Known anchor height Y_w (m).")
    parser.add_argument("--known-landing-x", type=float, default=None, help="Known landing X_w (m).")
    parser.add_argument("--known-landing-z", type=float, default=None, help="Known landing Z_w (m).")
    parser.add_argument("--trials", type=int, default=30, help="Monte Carlo trials per sweep point.")
    parser.add_argument("--fps", type=float, default=30.0, help="Simulation FPS.")
    parser.add_argument("--output-json", type=str, default=None, help="Optional JSON output path.")

    args = parser.parse_args()
    if args.mode == "benchmark":
        report = run_stage4_simulation_benchmark(num_trials=args.trials, fps=args.fps)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if args.output_json:
            out_path = Path(args.output_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0

    if not args.csv:
        parser.error("--csv is required when --mode fit is selected.")
    return run_csv_fit_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
