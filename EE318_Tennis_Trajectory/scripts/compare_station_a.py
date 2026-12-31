"""Reproduce station A calibration comparisons without modifying any live config."""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'EE318_Tennis_Trajectory'))

from src.calibrate import refine_marker_edges, solve_marker_pose
from src.calibration_manager import CalibrationManager
from src.camera_geometry import CameraModel, ray_ground_intersection
from scripts.evaluate_throw_prefix import replay
from scripts.verify_extrinsic_stage3 import verify_ground_point


def optimize_focal_scale(obj, img, K, D, limit=.1):
    """Profile a common fx/fy multiplier. Keep aspect ratio, principal point and distortion."""
    def solve(scale):
        matrix = K.copy()
        matrix[:2, :2] *= scale
        ok, r, t = cv2.solvePnP(obj, img, matrix, D, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            raise ValueError("No pose for focal-scale diagnostic")
        projected = cv2.projectPoints(obj, r, t, matrix, D)[0].reshape(-1, 2)
        return np.sum((projected - img) ** 2), matrix, r, t

    lo, hi = 1 - limit, 1 + limit
    for _ in range(24):
        a = (2 * lo + hi) / 3
        b = (lo + 2 * hi) / 3
        if solve(a)[0] < solve(b)[0]:
            hi = b
        else:
            lo = a
    return solve((lo + hi) / 2)[1:]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score_shots(folder, out, camera, name):
    dest = out / name
    replay(folder, camera, (340, 150), dest)
    # Require identical tracker measurements, including lock state and frame numbers.
    if (dest / "区域追踪.csv").read_bytes() != (folder / "区域追踪.csv").read_bytes():
        raise ValueError("Tracker output differs from original trial")
    with (dest / "区域提前预测.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (folder / "试抛区间.csv").open() as f:
        trials = list(csv.DictReader(f))
    for trial in trials:
        ray = camera.pixel_to_ray(float(trial["u"]), float(trial["v"]))
        ref = ray_ground_intersection(ray.origin_world, ray.direction_world, ground_y=0.)
        for lead in [250, 200, 150, 100, 50]:
            last = next((r for r in reversed(rows) if r["ball"] == trial["ball"]
                         and float(r["lead_ms"]) >= lead), None)
            status = last["status"] if last else "NO_LOCK"
            base = [name, trial["ball"], lead, last["frame"] if last else "",
                    last["lead_ms"] if last else "", status, round(ref[0]*100, 2), round(ref[2]*100, 2)]
            if status == "SUCCESS":
                xyz = np.array([float(last["X_cm"]), 0, float(last["Z_cm"])]) / 100
                target = [float(trial["u"]), float(trial["v"])]
                px = np.linalg.norm(camera.project_points(xyz) - target)
                yield base + [last["X_cm"], last["Z_cm"], last["error_cm"], round(px, 2)]
            else:
                yield base + [""] * 4


def compare(records, out):
    manager = CalibrationManager(str(records / "12_纵向复测"))
    K, D, res = manager.load_intrinsics()
    layout = manager.load_field_layout()
    r0, t0, session = manager.load_extrinsic()
    corners = read(records / "12_纵向复测/检测.json")["corners"]
    ids = sorted(map(int, corners))
    obj = np.concatenate([layout[i].corners_world_m for i in ids]).astype(float)
    raw = np.array([corners[str(i)] for i in ids], dtype=float)
    image = str(records.parent / "截图/10_外参现场.png")
    gray = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
    if gray is None or gray.shape[::-1] != tuple(res):
        raise ValueError("Check original calibration image and resolution")
    # Match the live BGR pipeline for the new solver. The earlier subpixel
    # experiment used OpenCV's grayscale PNG decoder, which rounds differently.
    live_gray = cv2.cvtColor(cv2.imread(image), cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(live_gray, (3, 3), .8)
    edge = np.concatenate([refine_marker_edges(blurred, pts) for pts in raw])
    raw = raw.reshape(-1, 2)
    sub = cv2.cornerSubPix(gray, raw.astype(np.float32), (3, 3), (-1, -1),
                           (3, 50, .001)).astype(float)
    # Fit on markers alone. Targets and throws are read only after solving.
    r1, t1, _ = solve_marker_pose(obj, sub, K, D)
    r2, t2, _ = solve_marker_pose(obj, edge, K, D)
    K3, r3, t3 = optimize_focal_scale(obj, edge, K, D)
    variants = [("原外参", K, r0, t0, raw), ("亚像素", K, r1, t1, sub),
                ("边线", K, r2, t2, edge), ("焦距试验", K3, r3, t3, edge)]
    report = dict(note="焦距试验仅作诊断，不能用单帧拟合结果替代棋盘格内参。", session=session, ids=ids, distortion=D.tolist(), resolution=res,
                  edge_corners=edge.tolist(), held_out={})
    for mid in ids:
        keep = np.repeat(np.array(ids) != mid, 4)
        k, r, t = optimize_focal_scale(obj[keep], edge[keep], K, D)
        pred = cv2.projectPoints(obj[~keep], r, t, k, D)[0].reshape(-1, 2)
        report["held_out"][mid] = dict(scale=float(k[0, 0]/K[0, 0]),
            test_mean_px=float(np.linalg.norm(pred-edge[~keep], axis=1).mean()))
    targets = [read(records / f / "验证.json")[0] for f in ("13_V1验证", "16_V2验证")]
    targets.append(read(records / "17_V3验证/验证.json")["results"][session])
    out.mkdir(exist_ok=True, parents=True)
    scores = []
    for name, k, r, t, observations in variants:
        projected = cv2.projectPoints(obj, r, t, k, D)[0].reshape(-1, 2)
        errors = np.linalg.norm(projected - observations, axis=1)
        mean = float(errors.mean())
        camera = CameraModel(k, D, r, t, res)
        checks = [verify_ground_point(camera, q["pixel_uv"], q["gt_world_xz_m"], mean, name)
                  for q in targets]
        report[name] = dict(matrix=k.tolist(), rvec=r.tolist(), tvec=t.tolist(),
            mean_px=mean, rms_px=float(np.sqrt(np.mean(errors**2))),
            raw_mean_px=float(np.linalg.norm(projected - raw, axis=1).mean()),
            edge_mean_px=float(np.linalg.norm(projected - edge, axis=1).mean()),
            corner_errors_px=errors.reshape(-1, 4).tolist(), targets=checks)
        print(name, mean, [q["ground_error_cm"] for q in checks], flush=True)
        scores.extend(score_shots(records / "15_试抛01", out, camera, name))
    (out / "外参诊断.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    with (out / "提前量对比.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["方案", "球", "档位_ms", "帧", "提前_ms", "状态", "参考X_cm",
                    "参考Z_cm", "预测X_cm", "预测Z_cm", "误差_cm", "落点像素偏差_px"])
        w.writerows(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=ROOT / "开机测试/采集记录")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.records, args.output)

