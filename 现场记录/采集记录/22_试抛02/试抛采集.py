"""Station A: one operator-triggered trial. No video is saved before START."""
import csv
import json
import shutil
import threading
import time
from pathlib import Path

import cv2 as cv
import numpy as np

trial = Path(__file__).resolve().parent
archive = trial.parents[1]
cfg = archive.parent / 'EE318_Tennis_Trajectory/config'
shots = archive / '截图' / trial.name
movies = archive / '视频' / trial.name
win = 'Tennis Live | 22'


def check_pose(gray, cal, layout, ref):
    intr, ext = cal['intrinsics'], cal['extrinsic_current']
    centers = np.float64([m['center_world_m'] for m in layout['markers']])
    projected = cv.projectPoints(centers, np.array(ext['rvec']), np.array(ext['tvec']),
                                 np.array(intr['camera_matrix']), np.array(intr['dist_coeffs']))[0]
    rows = []
    for marker, (x, y) in zip(layout['markers'], np.rint(projected.reshape(-1, 2)).astype(int)):
        r = 26 if marker['id'] in (10, 14) else 40
        patch = ref[y-r:y+r, x-r:x+r]
        search = gray[y-r-12:y+r+12, x-r-12:x+r+12]
        score = cv.matchTemplate(search, patch, cv.TM_CCOEFF_NORMED)
        _, peak, _, (u, v) = cv.minMaxLoc(score)
        rows.append(dict(id=marker['id'], correlation=round(peak, 4), dx=u-12, dy=v-12))
    good = all(p['correlation'] >= .8 and np.hypot(p['dx'], p['dy']) <= 3 for p in rows)
    return bool(good), rows


def save(frames, ticks, complete, movie):
    raw = trial / '灰度原帧.npy'
    times = np.array(ticks, dtype=np.int64)
    elapsed = (times-times[0]) / 1e9
    dt = np.diff(elapsed) * 1000
    with raw.open('xb') as f:
        np.save(f, frames)
    with (trial/'时间戳.csv').open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['frame', 't', 'monotonic_ns'])
        w.writerows(zip(range(len(times)), elapsed, ticks))
    fps = (len(times)-1)/elapsed[-1] if len(dt) else 0
    meta = dict(session_id='session_d8d3e0a9', camera='LRCP V720P', requested_fps=120,
                frames=len(times), duration_s=float(elapsed[-1]), fps=float(fps), complete=complete,
                clock='monotonic_ns after camera read', max_dt_ms=float(max(dt, default=0)),
                gaps_over_16ms=int((dt > 16).sum()), monotonic=bool(np.all(dt>0)),
                video=str(movie.relative_to(archive.parent)), video_verified=False)
    report = trial/'录制结果.json'
    report.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    writer = cv.VideoWriter(str(movie), cv.VideoWriter_fourcc(*'mp4v'), fps or 120, (1280,720))
    if not writer.isOpened():
        raise RuntimeError('MP4 writer unavailable; raw frames saved')
    try:
        for frame in frames:
            writer.write(cv.cvtColor(frame, cv.COLOR_GRAY2BGR))
    finally:
        writer.release()
    reader = cv.VideoCapture(str(movie))
    decoded = 0
    while reader.grab():
        decoded += 1
    reader.release()
    meta['decoded'] = decoded
    meta['video_verified'] = decoded == len(frames)
    report.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    print('SAVED', meta, flush=True)


def main():
    cal = json.loads((cfg/'camera_calib.json').read_bytes())
    layout = json.loads((cfg/'field_layout.json').read_bytes())
    ext = cal['extrinsic_current']
    if ext['session_id'] != 'session_d8d3e0a9' or not ext['valid']:
        raise RuntimeError('Check calibration')
    ref = cv.imread(str(trial.parent/'20_开灯复核/现场.png'), cv.IMREAD_GRAYSCALE)
    movie = movies / '试抛.mp4'
    if movie.exists() or any((trial/name).exists() for name in ('灰度原帧.npy','时间戳.csv','录制结果.json')):
        raise FileExistsError('Trial already recorded')
    if shutil.disk_usage(trial).free < 3_000_000_000:
        raise RuntimeError('Low disk space')
    shots.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    cam = cv.VideoCapture(0, cv.CAP_AVFOUNDATION)
    done = threading.Event()
    stop = threading.Event()
    ticks, errors = [], []
    latest = None
    start = None
    buffer = None
    ready = False
    complete = False

    def acquire():
        nonlocal latest, complete
        try:
            while not stop.is_set():
                ok, image = cam.read()
                now = time.monotonic_ns()
                if not ok or image.shape[:2] != (720,1280):
                    raise RuntimeError('No 1280x720 camera frame')
                gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
                latest = (gray, now)
                if start is not None and now >= start:
                    if now >= start + 10_000_000_000:
                        complete = True
                        break
                    if len(ticks) >= len(buffer):
                        raise RuntimeError('Frame buffer full')
                    buffer[len(ticks)] = gray
                    ticks.append(now)
        except Exception as error:
            errors.append(error)
        finally:
            done.set()

    def click(event, x, y, flags, data):
        nonlocal start, buffer
        if event != cv.EVENT_LBUTTONDOWN or y < 454:
            return
        if x >= 610:
            stop.set()
        elif x < 600 and ready and start is None:
            buffer = np.empty((1350,720,1280), np.uint8)
            start = time.monotonic_ns() + 3_000_000_000
            print('COUNTDOWN 3s then REC 10s', flush=True)

    worker = threading.Thread(target=acquire, daemon=True)
    try:
        for prop, val in [(3,1280),(4,720),(5,120)]:
            cam.set(prop,val)
        warm = []
        for i in range(105):
            ok, frame = cam.read()
            if not ok or frame.shape[:2] != (720,1280):
                raise RuntimeError('Check LRCP and camera access')
            if i >= 25:
                warm.append(time.monotonic())
        fps = (len(warm)-1)/(warm[-1]-warm[0])
        gray = cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
        matched, rows = check_pose(gray, cal, layout, ref)
        ready = matched and 105 <= fps <= 135
        print('CHECK', round(fps,2), rows, 'ready:', ready, flush=True)
        if not any(p['correlation'] >= .65 for p in rows):
            raise RuntimeError('Scene not recognized; no frames saved')
        photo = shots/f'预览_{stamp}.png'
        if not cv.imwrite(str(photo),gray):
            raise IOError(photo)
        report = dict(session=ext['session_id'], fps=fps, offsets=rows, ready=ready, photo=photo.name)
        (trial/f'预检_{stamp}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
        if ready:
            for name in ('camera_calib.json','field_layout.json'):
                target = trial/name
                if not target.exists():
                    shutil.copyfile(cfg/name,target)
                if target.read_bytes() != (cfg/name).read_bytes():
                    raise RuntimeError('Snapshot mismatch')
            movies.mkdir(parents=True,exist_ok=True)
        cv.namedWindow(win,cv.WINDOW_AUTOSIZE)
        cv.setMouseCallback(win,click)
        worker.start()
        timeout = time.monotonic()+600
        first = True
        while not done.is_set() and not stop.is_set():
            if start is None and time.monotonic()>timeout:
                break
            if latest is None:
                done.wait(.01)
                continue
            image, now = latest
            display = np.zeros((516,800,3),np.uint8)
            display[:450] = cv.cvtColor(cv.resize(image,(800,450)),cv.COLOR_GRAY2BGR)
            cv.rectangle(display,(213,94),(798,448),(0,215,255),1)
            cv.circle(display,(409,318),13,(50,240,100),2)
            label = 'START    |    3s delay    /    10s capture' if ready else 'HOLD   |   Check camera / markers'
            color = (65,116,21) if ready else (20,80,165)
            if start is not None:
                t = (now-start)*1e-9
                label = f'GET READY     {max(1,int(np.ceil(-t)))}' if t<0 else f'REC    {max(0,10-t):.1f}s left     {len(ticks)} frames'
                color = (30,40,195) if t>=0 else (15,120,180)
            cv.rectangle(display,(0,455),(599,515),color,-1)
            cv.putText(display,label,(18,494),cv.FONT_HERSHEY_SIMPLEX,.76,(255,255,255),2,cv.LINE_AA)
            cv.putText(display,'STOP / Q',(638,494),cv.FONT_HERSHEY_SIMPLEX,.8,(255,255,255),2,cv.LINE_AA)
            cv.imshow(win,display)
            key = cv.waitKey(25) & 255
            if key in (27,ord('q')) or cv.getWindowProperty(win,cv.WND_PROP_VISIBLE)<1:
                break
            if first:
                print('LIVE',photo,flush=True)
                first=False
    finally:
        stop.set()
        if worker.ident is not None:
            worker.join()
        cam.release()
        cv.destroyAllWindows()
        if ticks:
            print('Saving raw frames and MP4...',flush=True)
            save(buffer[:len(ticks)],ticks,complete,movie)
    if errors:
        raise errors[0]


if __name__ == '__main__':
    main()
