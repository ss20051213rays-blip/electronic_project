"""Station A: one operator-triggered trial. No video is saved before START."""
import csv
import json
import shutil
import sys
import threading
import time
from pathlib import Path

import cv2 as cv
import numpy as np

archive = Path(PROJECT) / '现场记录'
cfg = archive.parent / 'EE318_Tennis_Trajectory/config'
MAX_CAPTURE_FRAMES = 1350


def next_group(base):
    numbers = [21]
    for category in ('视频','截图','采集记录'):
        for path in (base/category).iterdir():
            prefix = path.name.partition('_')[0]
            if prefix.isdecimal():
                numbers.append(int(prefix))
    n = max(numbers)
    last = base/'采集记录'/f'{n:02d}_试抛{n-20:02d}'
    if n < 22 or not last.is_dir() or any((last/f).exists() for f in ('录制结果.json','时间戳.csv','灰度原帧.npy')) or (base/'视频'/last.name/'试抛.mp4').exists():
        n += 1
    return base/'采集记录'/f'{n:02d}_试抛{n-20:02d}'


trial = next_group(archive)
shots = archive / '截图' / trial.name
movies = archive / '视频' / trial.name
win = 'Tennis Live | ' + trial.name.partition('_')[0]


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


def analysis_components():
    # The embedded Python is isolated; these modules live in the source tree, not the bundle.
    runtime_root = str(cfg.parent)
    if runtime_root not in sys.path:
        sys.path.insert(0, runtime_root)
    from scripts.tennis_live import live_analysis
    return live_analysis


def draw_analysis(display, result, lane_error):
    if result is None:
        lines = ['ANALYSIS PAUSED: capture continues' if lane_error else 'ANALYSIS: waiting for fresh result']
    else:
        label = f'F{result.frame.index}' if result.frame.index >= 0 else 'PREVIEW'
        lines = [f'{label}  {result.track_state} / {result.fit_status}  N={result.observation_count}']
        if result.uv is not None:
            u, v = result.uv
            cv.circle(display, (round(u*.625), round(v*.625)), 7, (255,220,75), 2)
        if result.xyz_m is not None:
            lines.append('XYZ cm: ' + '  '.join(f'{x*100:.1f}' for x in result.xyz_m))
        if result.landing_xz_m is not None:
            x, z = (v*100 for v in result.landing_xz_m)
            lines.append(f'LAND XZ cm: {x:.1f}, {z:.1f}   +{result.forecast_ms:.0f} ms from frame')
        if result.landing_uv is not None:
            u, v = result.landing_uv
            cv.drawMarker(display, (round(u*.625), round(v*.625)), (240,120,255), cv.MARKER_CROSS, 19, 2)
    cv.rectangle(display, (0,0), (490, len(lines)*19+8), (29,32,32), -1)
    for i, line in enumerate(lines):
        cv.putText(display, line, (10,20+i*19), cv.FONT_HERSHEY_SIMPLEX, .50, (240,240,240), 1, cv.LINE_AA)


def save_analysis_timing(path, records, overlays):
    with path.open('x', newline='') as f:
        w = csv.writer(f)
        w.writerow(['frame', 'capture_read_ns', 'result_available_ns', 'overlay_submit_ns',
                    'track_state', 'fit_status', 'observation_count', 'u_px', 'v_px', 'x_m', 'y_m',
                    'z_m', 'landing_x_m', 'landing_z_m', 'forecast_ms_from_capture_read'])
        for index, capture_ns, available_ns, *values in records:
            w.writerow([index, capture_ns, available_ns, overlays.get(index), *values])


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
    if shutil.disk_usage(archive).free < 3_000_000_000:
        raise RuntimeError('Low disk space')
    trial.mkdir(exist_ok=True)
    shots.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    cam = cv.VideoCapture(DEVICE, cv.CAP_AVFOUNDATION)
    done = threading.Event()
    stop = threading.Event()
    ticks, errors = [], []
    latest = None
    start = None
    buffer = None
    ready = False
    complete = False
    analysis = lane = None
    analysis_error = None
    overlay_times = {}
    last_overlay_frame = -1

    def acquire():
        nonlocal latest, complete
        try:
            while not stop.is_set():
                ok, image = cam.read()
                now = time.monotonic_ns()
                if not ok or image.shape[:2] != (720,1280):
                    raise RuntimeError('No 1280x720 camera frame')
                gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
                gray.setflags(write=False)
                index = -1  # Preview frames don't appear in the recording timeline.
                if start is not None and now >= start:
                    if now >= start + 10_000_000_000:
                        complete = True
                        break
                    if len(ticks) >= len(buffer):
                        raise RuntimeError('Frame buffer full')
                    index = len(ticks)
                    buffer[index] = gray
                    ticks.append(now)
                latest = (gray, now)
                if lane is not None:
                    lane.submit(analysis.Frame(index, now, gray))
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
            buffer = np.empty((MAX_CAPTURE_FRAMES,720,1280), np.uint8)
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
            if ANALYZE:
                try:
                    analysis = analysis_components()
                    lane = analysis.LatestFrameLane(analysis.LiveAnalyzer(analysis.camera_from_snapshot(cal)),
                                                    max_recorded=MAX_CAPTURE_FRAMES)
                except Exception as error:
                    analysis_error = str(error)
                    print('ANALYSIS UNAVAILABLE; capture-only:', error, flush=True)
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
            if lane is not None and lane.error and analysis_error is None:
                analysis_error = lane.error
                print('ANALYSIS STOPPED; capture continues:', analysis_error, flush=True)
            result = lane.latest() if lane is not None and not analysis_error else None
            if result is not None:
                if time.monotonic_ns() - result.frame.captured_ns <= 150_000_000:
                    # Never draw a result on another camera image even if analysis lags.
                    image = result.frame.gray
                else:
                    result = None
            display = np.zeros((516,800,3),np.uint8)
            display[:450] = cv.cvtColor(cv.resize(image,(800,450)),cv.COLOR_GRAY2BGR)
            cv.rectangle(display,(213,94),(798,448),(0,215,255),1)
            cv.circle(display,(409,318),13,(50,240,100),2)
            if ANALYZE:
                draw_analysis(display, result, analysis_error)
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
            # Return from imshow is a submission timestamp, not a screen presentation report.
            if result is not None and result.frame.index > last_overlay_frame:
                submitted = time.monotonic_ns()
                last_overlay_frame = result.frame.index
                overlay_times[last_overlay_frame] = submitted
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
        if lane is not None:
            stopped = lane.close()
            print(f'ANALYSIS submitted={lane.submitted} processed={lane.processed} '
                  f'replaced={lane.replaced} overlay_frames={len(overlay_times)} stopped={stopped}', flush=True)
        cv.destroyAllWindows()
        if ticks:
            print('Saving raw frames and MP4...',flush=True)
            save(buffer[:len(ticks)],ticks,complete,movie)
            if ANALYZE:
                records = lane.records() if lane is not None else ()
                save_analysis_timing(trial/'实时分析提交.csv', records, overlay_times)
            with (archive/'录制索引.md').open('a',encoding='utf8') as index:
                index.write(f'\n\n## {trial.name} · {stamp} · {"录制完成" if complete else "提前停止"}，待复核\n\n'
                            f'[视频](视频/{trial.name}/试抛.mp4) · [预览](截图/{trial.name}/{photo.name}) · '
                            f'[采集记录](采集记录/{trial.name}/录制结果.json) · {len(ticks)} 帧\n')
    if errors:
        raise errors[0]


if CHECK_ONLY:
    ref = cv.imread(str(archive/'采集记录/20_开灯复核/现场.png'),0)
    cal, layout = [json.loads((cfg/f).read_bytes()) for f in ('camera_calib.json','field_layout.json')]
    assert check_pose(ref,cal,layout,ref)[0]
    assert not check_pose(np.roll(ref,6,axis=1),cal,layout,ref)[0]
    analysis = analysis_components()
    processor = analysis.LiveAnalyzer(analysis.camera_from_snapshot(cal))
    assert processor.process(analysis.Frame(0, 0, ref)).track_state == 'WARMUP'
    print('Self-check OK (no camera):',win, trial, cv.currentUIFramework())
elif __name__ == '__main__':
    main()
