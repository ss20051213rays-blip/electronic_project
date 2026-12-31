"""Recheck the original station A board images against the experimental focal scale."""
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "EE318_Tennis_Trajectory"))
from src.calibration_manager import CalibrationManager


def check(report_path):
    manager = CalibrationManager(report_path.parents[1] / "12_纵向复测")
    K, D, resolution = manager.load_intrinsics()
    alt = np.asarray(json.loads(report_path.read_text())["焦距试验"]["matrix"])
    grid = np.zeros((40, 3), np.float32)
    grid[:, :2] = np.mgrid[0:8, 0:5].T.reshape(-1, 2) * np.float32(.05)
    points = []
    images = ROOT / "EE318_Tennis_Trajectory/data/calibration_images"
    for fn in sorted(images.glob("calib_*.png")):
        gray = cv2.imread(str(fn), cv2.IMREAD_GRAYSCALE)
        if gray.shape[::-1] != resolution:
            raise ValueError(fn)
        found, corners = cv2.findChessboardCorners(gray, (8, 5))
        if found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), (3, 30, .001))
        else:
            found, corners = cv2.findChessboardCornersSB(gray, (8, 5))
        if not found:
            raise ValueError(fn)
        points.append(corners)

    def rms(samples, matrix, distortion):
        squared = []
        for pixels in samples:
            ok, r, t = cv2.solvePnP(grid, pixels, matrix, distortion)
            if not ok:
                raise ValueError("No board pose")
            projected = cv2.projectPoints(grid, r, t, matrix, distortion)[0]
            squared.append(np.sum((pixels.reshape(-1, 2) - projected.reshape(-1, 2))**2, axis=-1))
        return float(np.sqrt(np.mean(squared)))

    report = {"images": len(points), "original_rms_px": rms(points, K, D),
              "trial_rms_px": rms(points, alt, D), "folds": []}
    for fold in range(4):
        train = [p for i, p in enumerate(points) if i % 4 != fold]
        _, k, d, _, _ = cv2.calibrateCamera([grid]*len(train), train, resolution, None, None)
        report["folds"].append(dict(fx=k[0, 0], fy=k[1, 1],
                                    held_out_rms_px=rms(points[fold::4], k, d)))
    print(report)
    (report_path.parent / "棋盘格交叉验证.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())

