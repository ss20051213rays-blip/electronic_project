"""Hands-free checkerboard preview and check against the existing intrinsics."""
from pathlib import Path
import argparse
import sys
import time
import csv
import cv2 as cv
import numpy as np

project = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project))
from scripts.capture_calib_images import detect_corners_fast, detect_corners_full
from src.calibration_manager import CalibrationManager


def main(total=20):
    K, D, size = CalibrationManager(project/'config').load_intrinsics()
    folder = project.parent/'现场记录/采集记录/19_内参复核'/time.strftime('%Y%m%d_%H%M%S')
    folder.mkdir(parents=True, exist_ok=False)
    grid = np.zeros((40, 3), np.float32)
    grid[:, :2] = np.mgrid[:8, :5].T.reshape(-1, 2)*.05
    win = 'Tennis Live'
    cam = cv.VideoCapture(0, cv.CAP_AVFOUNDATION)
    cam.set(3, 1280)
    cam.set(4, 720)
    cam.set(5, 120)
    count = 0
    interval = 2.0
    deadline = None
    retry = 0
    flash = 0
    active = True
    stop = False
    message = ''

    def click(event, x, y, flags, data):
        nonlocal active, stop, deadline
        if event == cv.EVENT_LBUTTONDOWN and y >= 396:
            if x < 320:
                active = not active
                deadline = time.monotonic() + interval
            else:
                stop = True

    try:
        cv.namedWindow(win)
        cv.moveWindow(win, 40, 50)
        cv.setMouseCallback(win, click)
        with (folder/'检查.csv').open('w', newline='') as log:
            writer = csv.writer(log)
            writer.writerow(['file', 'center_u', 'center_v', 'rms_px', 'elapsed_s', 'status'])
            first = True
            while not stop:
                ok, frame = cam.read()
                if not ok or frame.shape[1::-1] != size:
                    raise RuntimeError('Camera unavailable or resolution mismatch')
                gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                now = time.monotonic()
                found, pts = detect_corners_fast(gray, (8, 5))
                if first:
                    print('LIVE', size, cam.get(5), folder, flush=True)
                    first = False
                if deadline is None:
                    start = now
                    deadline = start + interval
                status = f'Next photo in {max(0, deadline-now):.1f}s' if active else 'Paused'
                if active and now >= deadline:
                    status = 'Ready - show entire board'
                good = False
                if active and count < total and now >= deadline and (found or now >= retry):
                    retry = now + .35
                    good, corners = detect_corners_full(gray, (8, 5))
                    if good:
                        x, y = corners.reshape(-1, 2).mean(0)
                        good, r, t = cv.solvePnP(grid, corners, K, D)
                if good:
                    count += 1
                    deadline = now + interval
                    name = f'calib_{count:03d}.png'
                    if not cv.imwrite(str(folder/name), frame):
                        raise IOError(name)
                    diff = cv.projectPoints(grid, r, t, K, D)[0].reshape(-1, 2)-corners.reshape(-1, 2)
                    rms = np.sqrt(np.mean(np.sum(diff**2, axis=1)))
                    writer.writerow([name, x, y, rms, round(now-start, 4), 'OK'])
                    log.flush()
                    message = f'Saved {count}   RMS {rms:.2f} px'
                    print(message, flush=True)
                    flash = time.monotonic()+.6
                if count >= total:
                    status = f'Done - {total} saved'
                vis = np.zeros((442, 640, 3), np.uint8)
                vis[36:396] = cv.resize(frame, (640, 360))
                if found:
                    cv.drawChessboardCorners(vis[36:396], (8, 5), pts/2, True)
                if now < flash and count < total:
                    status = message
                vis[396:, :319] = (35, 130, 60)
                vis[396:, 321:] = (50, 50, 65)
                cv.putText(vis, f'{count}/{total}   {status}', (12, 26), 0, .72, (80, 240, 130) if found else (60, 180, 255), 2, cv.LINE_AA)
                for label, x in [('PAUSE' if active else 'RESUME', 106), ('CLOSE', 440)]:
                    cv.putText(vis, label, (x, 427), 0, .75, (255, 255, 255), 2, cv.LINE_AA)
                cv.imshow(win, vis)
                if count >= total:
                    cv.waitKey(1200)
                    break
                if cv.waitKey(10) in (27, ord('q')) or cv.getWindowProperty(win, cv.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        cam.release()
        cv.destroyAllWindows()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    main(args.count)
