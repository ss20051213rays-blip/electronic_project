"""Offline prefix evaluation. Run from repository root with a trial directory."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "EE318_Tennis_Trajectory"))
from src.mono_tracker import MonoBallTracker
from src.camera_geometry import CameraModel, ray_ground_intersection
from src.calibration_manager import CalibrationManager
from src.trajectory_fitter import GravityTrajectoryFitter


def replay(folder, camera, roi, output=None, *, video_reference=True):
    output = folder if output is None else Path(output)
    output.mkdir(exist_ok=True, parents=True)
    frames = np.load(folder / "灰度原帧.npy", mmap_mode="r")
    times = np.loadtxt(folder / "时间戳.csv", delimiter=",", skiprows=1)[:, 1]
    assert len(frames) == len(times) and np.all(np.diff(times) > 0)
    with (folder / "试抛区间.csv").open() as source:
        trials = list(csv.DictReader(source))
    x0, y0 = roi or (0, 0)
    name = "区域" if roi else "全图"
    tracker = MonoBallTracker(max_radius=18, max_area=800) if roi else MonoBallTracker()
    fitter = GravityTrajectoryFitter()
    tracks = {}
    with (output / (name + "追踪.csv")).open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "u", "v", "state"])
        for i in range(max(int(row["contact"]) for row in trials)):
            dt = times[i] - times[i-1] if i else 1/120
            x, y, _, state, _ = tracker.process_frame(frames[i,y0:,x0:], dt=dt)
            if state == "LOCKED":
                tracks[i] = (x+x0, y+y0)
                writer.writerow([i, *tracks[i], state])

    with (output / (name + "提前预测.csv")).open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ball","frame","lead_ms","count","status","X_cm","Z_cm","error_cm","forecast_ms"])
        for trial in trials:
            hit = int(trial["contact"])
            # Only the development comparison uses a video-estimated contact pixel.
            reference = None
            if video_reference:
                ray = camera.pixel_to_ray(float(trial["u"]), float(trial["v"]))
                reference = np.array(ray_ground_intersection(ray.origin_world, ray.direction_world, ground_y=0.))[[0,2]]*100
            prefix = []
            for i in range(int(trial["start"]), hit):
                if i not in tracks:
                    continue
                prefix.append(i)
                result = fitter.fit_from_pixels(times[prefix], [tracks[j] for j in prefix], camera)
                row = [trial["ball"], i, round((times[hit]-times[i])*1000,2), len(prefix), result.status]
                if result.success:
                    point = result.landing_point[[0,2]]*100
                    future = (result.landing_time-times[i])*1000
                    if future <= 0:
                        row[-1] = "PAST"
                    error = None if reference is None else round(float(np.linalg.norm(point-reference)), 2)
                    row.extend([*np.round(point, 2), error, round(float(future), 2)])
                writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--roi", nargs=2, type=int, help="Top-left x y of fixed flight region")
    parser.add_argument("--config", default="EE318_Tennis_Trajectory/config")
    parser.add_argument("--output", type=Path, help="Write CSVs separately from source footage")
    parser.add_argument("--no-video-reference", action="store_true",
                        help="Require only ball,start,contact; leave error_cm blank for independent tape scoring")
    args = parser.parse_args()
    replay(args.folder, CameraModel.from_calibration_manager(CalibrationManager(config_dir=args.config)),
           args.roi, args.output, video_reference=not args.no_video_reference)
