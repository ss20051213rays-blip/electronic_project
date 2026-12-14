import argparse
from itertools import groupby
import math
import sys

import cv2
import numpy as np

from datasets import to_grayscale_3ch
from general import _progress, postprocess
from model import BallTrackerNet

try:
    import torch
except ImportError:
    torch = None


def resolve_device(device_arg: str = "auto"):
    req = (device_arg or "auto").strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


def read_video(path_video):
    cap = cv2.VideoCapture(path_video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = float(fps) if fps and fps > 0 else 30.0

    frames = []
    while cap.isOpened():
        ret, frame = cap.read()
        if ret and frame is not None:
            frames.append(frame)
        else:
            break
    cap.release()
    return frames, fps


def infer_model(frames, model, device, grayscale: bool = False, conf_threshold: int = 100):
    if len(frames) < 3:
        return [(None, None)] * len(frames), [-1.0] * len(frames)

    height, width = 360, 640
    orig_h, orig_w = frames[0].shape[:2]
    scale_x = float(orig_w) / 1280.0
    scale_y = float(orig_h) / 720.0

    dists = [-1.0] * 2
    ball_track = [(None, None)] * 2

    model.eval()
    with torch.no_grad():
        for num in _progress(range(2, len(frames)), desc="Infer", leave=True):
            f0 = cv2.resize(frames[num], (width, height))
            f1 = cv2.resize(frames[num - 1], (width, height))
            f2 = cv2.resize(frames[num - 2], (width, height))
            if grayscale:
                f0 = to_grayscale_3ch(f0)
                f1 = to_grayscale_3ch(f1)
                f2 = to_grayscale_3ch(f2)

            imgs = np.concatenate((f0, f1, f2), axis=2).astype(np.float32) / 255.0
            imgs = np.rollaxis(imgs, 2, 0)
            inp = np.expand_dims(imgs, axis=0)

            out = model(torch.from_numpy(inp).float().to(device))
            output = out.argmax(dim=1).detach().cpu().numpy()[0]
            x_pred, y_pred = postprocess(output, scale=2, conf_threshold=conf_threshold)
            if x_pred is not None and y_pred is not None:
                x_pred = float(x_pred * scale_x)
                y_pred = float(y_pred * scale_y)
            ball_track.append((x_pred, y_pred))

            if ball_track[-1][0] is not None and ball_track[-2][0] is not None:
                dist = math.hypot(
                    ball_track[-1][0] - ball_track[-2][0],
                    ball_track[-1][1] - ball_track[-2][1],
                )
            else:
                dist = -1.0
            dists.append(dist)
    return ball_track, dists


def remove_outliers(ball_track, dists, max_dist=100.0):
    n = len(ball_track)
    to_clear = set()
    for i in range(n):
        if dists[i] <= max_dist:
            continue
        next_bad = (i + 1 >= n) or (dists[i + 1] > max_dist) or (dists[i + 1] == -1)
        if next_bad:
            to_clear.add(i)
        elif i > 0 and dists[i - 1] == -1:
            to_clear.add(i - 1)
    for idx in to_clear:
        ball_track[idx] = (None, None)
    return ball_track


def split_track(ball_track, max_gap=4, max_dist_gap=80, min_track=5):
    list_det = [0 if x[0] is not None else 1 for x in ball_track]
    groups = [(k, sum(1 for _ in g)) for k, g in groupby(list_det)]

    cursor = 0
    min_value = 0
    result = []
    for i, (k, l) in enumerate(groups):
        if (k == 1) and (i > 0) and (i < len(groups) - 1):
            p_prev = ball_track[cursor - 1]
            p_next = ball_track[cursor + l]
            dist = math.hypot(p_prev[0] - p_next[0], p_prev[1] - p_next[1])
            if (l >= max_gap) or (dist / l > max_dist_gap):
                if cursor - min_value > min_track:
                    result.append([min_value, cursor])
                    min_value = cursor + l - 1
        cursor += l
    if len(list_det) - min_value > min_track:
        result.append([min_value, len(list_det)])
    return result


def interpolation(coords):
    def nan_helper(y):
        return np.isnan(y), lambda z: z.nonzero()[0]

    x = np.array([pt[0] if pt[0] is not None else np.nan for pt in coords], dtype=np.float64)
    y = np.array([pt[1] if pt[1] is not None else np.nan for pt in coords], dtype=np.float64)

    if np.any(~np.isnan(x)) and np.any(np.isnan(x)):
        nons, yy = nan_helper(x)
        x[nons] = np.interp(yy(nons), yy(~nons), x[~nons])
        nans, xx = nan_helper(y)
        y[nans] = np.interp(xx(nans), xx(~nans), y[~nans])

    return list(zip(x, y))


def write_track(frames, ball_track, path_output_video, fps, trace=7):
    if not frames:
        return
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*("mp4v" if str(path_output_video).lower().endswith(".mp4") else "XVID"))
    out = cv2.VideoWriter(path_output_video, fourcc, fps, (width, height))
    for num in range(len(frames)):
        frame = frames[num].copy()
        for i in range(trace):
            if num - i >= 0 and ball_track[num - i][0] is not None:
                x = int(round(ball_track[num - i][0]))
                y = int(round(ball_track[num - i][1]))
                cv2.circle(frame, (x, y), radius=max(1, 5 - i // 2), color=(0, 0, 255), thickness=-1)
            else:
                break
        out.write(frame)
    out.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run TrackNet PyTorch inference on video")
    parser.add_argument("--model_path", type=str, required=True, help="Path to .pt model")
    parser.add_argument("--video_path", type=str, required=True, help="Path to input video")
    parser.add_argument("--video_out_path", type=str, required=True, help="Path to output video")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cuda, mps, cpu")
    parser.add_argument("--grayscale", action="store_true", help="Convert input frames to 3-ch R=G=B gray")
    parser.add_argument("--conf_threshold", type=int, default=100, help="Peak confidence threshold")
    parser.add_argument("--extrapolation", action="store_true", help="Interpolate short missed gaps")
    args = parser.parse_args()

    if torch is None:
        print("[Error] PyTorch is required for infer_on_video.py")
        sys.exit(1)

    device = resolve_device(args.device)
    loaded = torch.load(args.model_path, map_location=device, weights_only=False)
    if isinstance(loaded, torch.nn.Module):
        model = loaded.to(device)
    else:
        model = BallTrackerNet().to(device)
        state = loaded["model_state_dict"] if isinstance(loaded, dict) and "model_state_dict" in loaded else loaded
        model.load_state_dict(state)
    model.eval()

    frames, fps = read_video(args.video_path)
    ball_track, dists = infer_model(frames, model, device, grayscale=args.grayscale, conf_threshold=args.conf_threshold)
    ball_track = remove_outliers(ball_track, dists)

    if args.extrapolation:
        subtracks = split_track(ball_track)
        for r in subtracks:
            ball_subtrack = ball_track[r[0] : r[1]]
            ball_track[r[0] : r[1]] = interpolation(ball_subtrack)

    write_track(frames, ball_track, args.video_out_path, fps)
