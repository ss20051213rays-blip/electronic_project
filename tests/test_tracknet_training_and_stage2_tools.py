"""
Unit and integration tests for Stage 2 TrackNet grayscale fine-tuning pipeline
and EE318 Stage 2 data tooling:
  - TrackNet_Training/general.py (postprocess uint8 wrap-around fix)
  - TrackNet_Training/gt_gen.py (multi-source, NaN safety, vis=-1 COAST exclusion, clip-level split)
  - TrackNet_Training/datasets.py (R=G=B gray, mix sampler weights, triplet augmentation)
  - EE318_Tennis_Trajectory/scripts/auto_label_mono.py (LOCKED-only + COAST=-1 exclusion)
  - EE318_Tennis_Trajectory/scripts/annotate_frames.py (9-col schema & GT independence)
  - EE318_Tennis_Trajectory/scripts/evaluate_stage2_detectors.py (metrics + unreadable accounting)
  - EE318_Tennis_Trajectory/src/tracknet_detector.py & scripts/infer_offline.py (gray + mono fallback)
"""

import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
TRAINING_DIR = ROOT_DIR / "TrackNet_Training"
EE318_DIR = ROOT_DIR / "EE318_Tennis_Trajectory"

for p in (str(EE318_DIR), str(TRAINING_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import datasets as tn_datasets  # noqa: E402
import general as tn_general  # noqa: E402
import gt_gen as tn_gt_gen  # noqa: E402
from scripts import annotate_frames, auto_label_mono, evaluate_stage2_detectors, infer_offline  # noqa: E402
from src.tracknet_detector import TrackNetDetector  # noqa: E402


def _write_synthetic_video(path: Path, frames: list[np.ndarray], fps: float = 30.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()


def test_general_postprocess_avoids_uint8_wraparound_and_decodes_peak():
    for peak_val in (128, 150, 200, 255):
        fmap = np.zeros((360 * 640,), dtype=np.int64)
        # (x=320, y=180) in 640x360 -> (640, 360) in 1280x720
        fmap[180 * 640 + 320] = peak_val
        x, y = tn_general.postprocess(fmap, scale=2, conf_threshold=100, method="peak")
        assert x == 640.0 and y == 360.0

    # Zero coordinate edge case (x=0, y=0) must not be treated as falsy missing detection
    fmap_zero = np.zeros((360, 640), dtype=np.int64)
    fmap_zero[0, 0] = 220
    xz, yz = tn_general.postprocess(fmap_zero, scale=2, conf_threshold=100, method="peak")
    assert xz == 0.0 and yz == 0.0

    # Below threshold returns (None, None)
    fmap_low = np.zeros((360, 640), dtype=np.int64)
    fmap_low[100, 100] = 99
    assert tn_general.postprocess(fmap_low, scale=2, conf_threshold=100, method="peak") == (None, None)

    # Hough fallback mode works on valid circular blob
    fmap_circle = np.zeros((360, 640), dtype=np.uint8)
    cv2.circle(fmap_circle, (200, 120), 4, 210, -1)
    xh, yh = tn_general.postprocess(fmap_circle, scale=2, conf_threshold=100, method="hough")
    assert xh is not None and abs(xh - 400.0) <= 4.0 and abs(yh - 240.0) <= 4.0


def _make_dummy_clip(clip_dir: Path, rows: list[dict], width: int = 64, height: int = 36):
    clip_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        img = np.full((height, width, 3), 40, dtype=np.uint8)
        cv2.imwrite(str(clip_dir / r["file name"]), img)
    with open(clip_dir / "Label.csv", mode="w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["file name", "visibility", "x-coordinate", "y-coordinate", "status"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def test_gt_gen_multi_source_clip_split_no_leakage_and_excludes_coast(tmp_path):
    pub_dir = tmp_path / "pub"
    self_dir = tmp_path / "self"
    out_dir = tmp_path / "out"

    # Public clips across game1 (including NaN coords when vis=0 and .DS_Store clutter)
    pub_rows_1 = [
        {"file name": f"{i:04d}.jpg", "visibility": "1", "x-coordinate": str(100 + i * 5), "y-coordinate": "200", "status": "0"}
        for i in range(6)
    ]
    pub_rows_2 = [
        {"file name": f"{i:04d}.jpg", "visibility": "0" if i % 2 == 0 else "1", "x-coordinate": "NaN" if i % 2 == 0 else "300", "y-coordinate": "" if i % 2 == 0 else "250", "status": "0"}
        for i in range(6)
    ]
    _make_dummy_clip(pub_dir / "game1" / "Clip1", pub_rows_1)
    _make_dummy_clip(pub_dir / "game1" / "Clip2", pub_rows_2)
    (pub_dir / ".DS_Store").write_text("junk")

    # Self clips with vis=-1 COAST rows that MUST be excluded from train/val supervision
    self_rows = [
        {"file name": "0000.jpg", "visibility": "0", "x-coordinate": "", "y-coordinate": "", "status": "0"},
        {"file name": "0001.jpg", "visibility": "1", "x-coordinate": "400", "y-coordinate": "300", "status": "0"},
        {"file name": "0002.jpg", "visibility": "1", "x-coordinate": "420", "y-coordinate": "310", "status": "0"},
        {"file name": "0003.jpg", "visibility": "-1", "x-coordinate": "", "y-coordinate": "", "status": "0"},
        {"file name": "0004.jpg", "visibility": "1", "x-coordinate": "460", "y-coordinate": "330", "status": "0"},
    ]
    _make_dummy_clip(self_dir / "clip_throw1", self_rows)

    summary = tn_gt_gen.build_dataset(
        sources=[("public_tracknet", pub_dir), ("mono_self", self_dir)],
        path_output=out_dir,
        train_rate=0.5,
        force_train_sources=["mono_self"],
        seed=42,
    )
    assert summary["excluded_negative_vis"] == 1
    assert summary["train_clips"] == 2  # 1 public + 1 mono_self
    assert summary["val_clips"] == 1

    train_rows = tn_datasets.load_label_rows(out_dir / "labels_train.csv")
    val_rows = tn_datasets.load_label_rows(out_dir / "labels_val.csv")
    assert all(r["vis"] >= 0 for r in train_rows + val_rows)
    assert all(r["source"] == "public_tracknet" for r in val_rows)
    assert any(r["source"] == "mono_self" for r in train_rows)

    # Zero clip overlap between train and val
    train_clips = {str(Path(r["gt_path"]).parent) for r in train_rows}
    val_clips = {str(Path(r["gt_path"]).parent) for r in val_rows}
    assert train_clips.isdisjoint(val_clips)

    # Verify Gaussian peak at (420, 310) in frame 0002 of mono_self
    hm_path = out_dir / "gts" / "mono_self" / "clip_throw1" / "0002.png"
    hm = cv2.imread(str(hm_path), cv2.IMREAD_UNCHANGED)
    assert hm.shape == (720, 1280)
    assert hm[310, 420] == 255


def test_datasets_grayscale_mix_weights_and_augmentation():
    bgr = np.zeros((36, 64, 3), dtype=np.uint8)
    bgr[:, :, 0] = 20
    bgr[:, :, 1] = 100
    bgr[:, :, 2] = 220
    g3 = tn_datasets.to_grayscale_3ch(bgr)
    assert g3.shape == (36, 64, 3)
    assert np.array_equal(g3[:, :, 0], g3[:, :, 1])
    assert np.array_equal(g3[:, :, 1], g3[:, :, 2])

    g2d = np.full((36, 64), 123, dtype=np.uint8)
    g3_from_2d = tn_datasets.to_grayscale_3ch(g2d)
    assert g3_from_2d.shape == (36, 64, 3)
    assert np.all(g3_from_2d == 123)

    rows = [{"source": "mono_self"}] * 10 + [{"source": "public_tracknet"}] * 90
    weights = tn_datasets.compute_mix_sample_weights(rows, self_source="mono_self", self_ratio=0.5)
    sum_self = sum(w for r, w in zip(rows, weights) if r["source"] == "mono_self")
    sum_pub = sum(w for r, w in zip(rows, weights) if r["source"] != "mono_self")
    assert math.isclose(sum_self, sum_pub, rel_tol=1e-6)

    # Augmentation flip symmetry check
    img1 = np.full((360, 640, 3), 50, dtype=np.uint8)
    gt_2d = np.zeros((360, 640), dtype=np.uint8)
    gt_2d[100, 100] = 255
    _, _, _, gt_flip, x_flip, y_flip = tn_datasets.apply_grayscale_augmentation(
        img1, img1, img1, gt_2d, x=200.0, y=200.0, vis=1,
        rng=np.random.default_rng(0), orig_width=1280, orig_height=720,
        flip_prob=1.0, jitter_prob=0.0, noise_prob=0.0,
    )
    assert x_flip == pytest.approx(1079.0)
    assert y_flip == pytest.approx(200.0)
    assert gt_flip[100, 639 - 100] == 255


def test_auto_label_mono_locked_only_and_excludes_coast(tmp_path):
    # Create synthetic 120fps video: 20 warmup frames + 28 moving ball frames + 4 occluded frames
    frames = []
    base = np.full((360, 640, 3), 30, dtype=np.uint8)
    for _ in range(22):
        frames.append(base.copy())
    for k in range(28):
        f = base.copy()
        bx = 100 + k * 14
        by = int(180 - 3 * k + 0.1 * k * k)
        cv2.circle(f, (bx, by), 7, (240, 240, 240), -1)
        frames.append(f)
    for _ in range(4):  # trigger COAST on occlusion
        frames.append(base.copy())

    vid_path = tmp_path / "toss_120.mp4"
    _write_synthetic_video(vid_path, frames, fps=120.0)
    ts_path = tmp_path / "toss_120_timestamps.csv"
    with open(ts_path, mode="w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t", "hw_t_ms", "sys_t_ns", "dt_ms"])
        for i in range(len(frames)):
            t = i / 120.0
            w.writerow([i, f"{t:.6f}", f"{t*1000:.3f}", int(t * 1e9), "8.333"])

    out_dir = tmp_path / "mono_self"
    res = auto_label_mono.process_video_to_clips(
        video_path=vid_path,
        output_dir=out_dir,
        timestamp_csv=ts_path,
        target_fps=30.0,
        target_width=1280,
        target_height=720,
        min_locked_frames=3,
        single_phase=True,
    )
    assert res["locked_frames"] >= 10
    assert res["coast_excluded_frames"] >= 1
    assert len(res["exported_clips"]) == 1

    label_csv = out_dir / res["exported_clips"][0] / "Label.csv"
    with open(label_csv, mode="r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert any(r["visibility"] == "1" for r in rows)
    assert any(r["visibility"] == "-1" for r in rows)
    for r in rows:
        if r["visibility"] == "1":
            assert r["x-coordinate"] != "" and r["y-coordinate"] != ""
        else:
            assert r["x-coordinate"] == "" and r["y-coordinate"] == ""


def test_annotate_frames_schema_and_gt_independence(tmp_path):
    frames = [np.full((180, 320, 3), 20, dtype=np.uint8) for _ in range(12)]
    vid = tmp_path / "val.mp4"
    _write_synthetic_video(vid, frames, fps=30.0)

    pred_csv = tmp_path / "preds.csv"
    with open(pred_csv, mode="w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t", "u", "v", "conf", "status", "detector_version"])
        for i in range(12):
            w.writerow([i, f"{i/30:.6f}", "123.40", "456.70", "200", "detected", "test"])

    rows = annotate_frames.sample_validation_frames(
        video_path=vid, num_frames=6, pred_csv=pred_csv, annotator="alice"
    )
    assert len(rows) == 6
    # Strict GT independence: u_pred must NEVER leak into u_gt
    assert rows[0]["u_pred"] == "123.40"
    assert rows[0]["u_gt"] == ""
    assert rows[0]["v_gt"] == ""

    rows[0]["u_gt"] = "120.0"
    rows[0]["v_gt"] = "450.0"
    rows[0]["quality_flag"] = "clear"
    rows[1]["quality_flag"] = "no_ball"
    rows[2]["is_readable"] = "False"
    rows[2]["quality_flag"] = "occluded_or_out"

    out_csv = tmp_path / "val_gt.csv"
    annotate_frames.save_annotation_csv(out_csv, rows)
    stats = annotate_frames.validate_annotation_csv(out_csv)
    assert stats["total"] == 6
    assert stats["annotated_ball"] == 1
    assert stats["no_ball"] == 1
    assert stats["unreadable"] == 1
    assert stats["unlabeled"] == 3


def test_evaluate_stage2_detectors_metrics_and_unreadable():
    gt_rows = [
        {"frame": "0", "t": "0.0", "u_pred": "", "v_pred": "", "u_gt": "100", "v_gt": "100", "annotator": "a", "is_readable": "True", "quality_flag": "clear"},
        {"frame": "1", "t": "0.1", "u_pred": "", "v_pred": "", "u_gt": "200", "v_gt": "200", "annotator": "a", "is_readable": "True", "quality_flag": "clear"},
        {"frame": "2", "t": "0.2", "u_pred": "", "v_pred": "", "u_gt": "300", "v_gt": "300", "annotator": "a", "is_readable": "True", "quality_flag": "clear"},
        {"frame": "3", "t": "0.3", "u_pred": "", "v_pred": "", "u_gt": "", "v_gt": "", "annotator": "a", "is_readable": "True", "quality_flag": "no_ball"},
        {"frame": "4", "t": "0.4", "u_pred": "", "v_pred": "", "u_gt": "", "v_gt": "", "annotator": "a", "is_readable": "True", "quality_flag": "no_ball"},
        {"frame": "5", "t": "0.5", "u_pred": "", "v_pred": "", "u_gt": "", "v_gt": "", "annotator": "a", "is_readable": "False", "quality_flag": "occluded_or_out"},
    ]
    preds = {
        0: (100.0, 100.0),  # TP err=0
        1: (206.0, 200.0),  # TP err=6
        2: (None, None),    # FN
        3: (None, None),    # TN
        4: (50.0, 50.0),    # FP
        5: (10.0, 10.0),    # unreadable -> excluded
    }
    res = evaluate_stage2_detectors.evaluate_predictions_against_gt(gt_rows, preds, match_radius=10.0)
    assert res["unreadable_excluded"] == 1
    assert res["tp"] == 2
    assert res["fp"] == 1
    assert res["tn"] == 1
    assert res["fn"] == 1
    assert res["precision"] == pytest.approx(2.0 / 3.0)
    assert res["recall"] == pytest.approx(2.0 / 3.0)
    assert res["mean_err_px"] == pytest.approx(3.0)


def test_tracknet_detector_grayscale_promotion_and_mono_offline(tmp_path):
    det = TrackNetDetector(model_path="__missing__.onnx", device="cpu", force_grayscale=True)
    gray2d = np.full((360, 640), 77, dtype=np.uint8)
    promoted = det._prepare_frame(gray2d)
    assert promoted.shape == (360, 640, 3) and np.all(promoted == 77)

    bgr = np.zeros((360, 640, 3), dtype=np.uint8)
    bgr[:, :, 2] = 200
    forced = det._prepare_frame(bgr)
    assert np.array_equal(forced[:, :, 0], forced[:, :, 1])
    assert np.array_equal(forced[:, :, 1], forced[:, :, 2])

    # MonoBallTracker fallback in infer_offline.py
    frames = [np.full((360, 640, 3), 25, dtype=np.uint8) for _ in range(28)]
    for k in range(20, 28):
        cv2.circle(frames[k], (120 + (k - 20) * 15, 180), 6, (235, 235, 235), -1)
    vid = tmp_path / "mono_fallback.mp4"
    _write_synthetic_video(vid, frames, fps=60.0)
    out_csv = tmp_path / "mono_out.csv"
    summary = infer_offline.run_offline_inference(
        video_path=str(vid),
        output_csv=str(out_csv),
        detector_engine="mono",
    )
    assert summary["total_frames"] == 28
    assert summary["detector_version"] == "MonoBallTracker_v2"
    assert summary["detected_frames"] >= 3
