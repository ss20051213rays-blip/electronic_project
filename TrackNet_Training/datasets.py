import csv
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:
    _TorchDataset = object


def to_grayscale_3ch(img: np.ndarray) -> np.ndarray:
    """Convert BGR or 2D grayscale image into a 3-channel (R=G=B) uint8 array."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 1:
        return np.repeat(img, 3, axis=2)
    gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def load_label_rows(csv_path) -> List[Dict]:
    """Load labels_train.csv / labels_val.csv using stdlib csv."""
    rows: List[Dict] = []
    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row = {k.strip(): v for k, v in raw.items() if k is not None}
            x_raw = str(row.get("x-coordinate", "")).strip()
            y_raw = str(row.get("y-coordinate", "")).strip()
            try:
                x = float(x_raw) if x_raw and x_raw.lower() != "nan" else -1.0
            except ValueError:
                x = -1.0
            try:
                y = float(y_raw) if y_raw and y_raw.lower() != "nan" else -1.0
            except ValueError:
                y = -1.0
            if not (math.isfinite(x) and math.isfinite(y)):
                x, y = -1.0, -1.0

            vis_raw = str(row.get("visibility", "0")).strip()
            status_raw = str(row.get("status", "0")).strip()
            rows.append(
                {
                    "path1": str(row.get("path1", "")).strip(),
                    "path2": str(row.get("path2", "")).strip(),
                    "path3": str(row.get("path3", "")).strip(),
                    "gt_path": str(row.get("gt_path", "")).strip(),
                    "x": x,
                    "y": y,
                    "status": int(float(status_raw)) if status_raw else 0,
                    "vis": int(float(vis_raw)) if vis_raw else 0,
                    "source": str(row.get("source", "")).strip() or "unknown",
                }
            )
    return rows


def compute_mix_sample_weights(
    rows: List[Dict],
    self_source: str = "mono_self",
    self_ratio: float = 0.5,
) -> List[float]:
    """
    Compute per-sample weights for WeightedRandomSampler so target-domain
    (`mono_self`) and public data are sampled at `self_ratio` : `1 - self_ratio`.
    Falls back to uniform weights if only one domain is present.
    """
    n_total = len(rows)
    if n_total == 0:
        return []
    n_self = sum(1 for r in rows if r.get("source") == self_source)
    n_other = n_total - n_self
    if n_self == 0 or n_other == 0 or not (0.0 < self_ratio < 1.0):
        return [1.0] * n_total

    w_self = (self_ratio * n_total) / float(n_self)
    w_other = ((1.0 - self_ratio) * n_total) / float(n_other)
    return [w_self if r.get("source") == self_source else w_other for r in rows]


def apply_grayscale_augmentation(
    img1: np.ndarray,
    img2: np.ndarray,
    img3: np.ndarray,
    gt_2d: np.ndarray,
    x: float,
    y: float,
    vis: int,
    rng: Optional[np.random.Generator] = None,
    orig_width: int = 1280,
    orig_height: int = 720,
    flip_prob: float = 0.5,
    jitter_prob: float = 0.5,
    noise_prob: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """
    Apply consistent temporal-triplet augmentation preserving R=G=B grayscale invariance.
    """
    if rng is None:
        rng = np.random.default_rng()

    # 1. Consistent horizontal flip across all 3 frames, heatmap, and coordinate
    if flip_prob > 0.0 and rng.random() < flip_prob:
        img1 = np.ascontiguousarray(img1[:, ::-1])
        img2 = np.ascontiguousarray(img2[:, ::-1])
        img3 = np.ascontiguousarray(img3[:, ::-1])
        gt_2d = np.ascontiguousarray(gt_2d[:, ::-1])
        if vis > 0 and x >= 0.0:
            x = float(orig_width - 1.0 - x)

    # 2. Mild consistent brightness/contrast shift across triplet (preserves inter-frame motion)
    if jitter_prob > 0.0 and rng.random() < jitter_prob:
        alpha = float(rng.uniform(0.92, 1.08))
        beta = float(rng.uniform(-8.0, 8.0))
        img1 = np.clip(img1.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
        img2 = np.clip(img2.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)
        img3 = np.clip(img3.astype(np.float32) * alpha + beta, 0.0, 255.0).astype(np.uint8)

    # 3. Mild 1-channel sensor noise broadcast equally across R=G=B
    if noise_prob > 0.0 and rng.random() < noise_prob:
        sigma = float(rng.uniform(1.0, 4.0))
        h, w = img1.shape[:2]
        for idx_frame, frame in enumerate((img1, img2, img3)):
            noise = rng.normal(0.0, sigma, size=(h, w, 1)).astype(np.float32)
            noisy = np.clip(frame.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
            if idx_frame == 0:
                img1 = noisy
            elif idx_frame == 1:
                img2 = noisy
            else:
                img3 = noisy

    return img1, img2, img3, gt_2d, x, y


class trackNetDataset(_TorchDataset):
    """Dataset loader for 3-frame TrackNet training/validation with optional R=G=B grayscale mode."""

    def __init__(
        self,
        mode: str,
        dataset_dir: str = "./datasets/trackNet",
        input_height: int = 360,
        input_width: int = 640,
        grayscale: bool = True,
        augment: bool = False,
        orig_width: int = 1280,
        orig_height: int = 720,
        seed: int = 42,
    ):
        assert mode in ("train", "val"), f"incorrect mode: {mode}"
        self.mode = mode
        self.path_dataset = str(dataset_dir)
        csv_path = os.path.join(self.path_dataset, f"labels_{mode}.csv")
        self.rows = load_label_rows(csv_path)
        print(f"mode = {mode}, samples = {len(self.rows)}, grayscale = {grayscale}, augment = {augment}")
        self.height = int(input_height)
        self.width = int(input_width)
        self.grayscale = bool(grayscale)
        self.augment = bool(augment) and (mode == "train")
        self.orig_width = int(orig_width)
        self.orig_height = int(orig_height)
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        p1 = os.path.join(self.path_dataset, row["path1"])
        p2 = os.path.join(self.path_dataset, row["path2"])
        p3 = os.path.join(self.path_dataset, row["path3"])
        p_gt = os.path.join(self.path_dataset, row["gt_path"])

        img1 = self._read_resized_frame(p1)
        img2 = self._read_resized_frame(p2)
        img3 = self._read_resized_frame(p3)
        gt_2d = self._read_resized_gt(p_gt)

        x = float(row["x"])
        y = float(row["y"])
        vis = int(row["vis"])

        if self.augment:
            img1, img2, img3, gt_2d, x, y = apply_grayscale_augmentation(
                img1,
                img2,
                img3,
                gt_2d,
                x,
                y,
                vis,
                rng=self.rng,
                orig_width=self.orig_width,
                orig_height=self.orig_height,
            )

        imgs = np.concatenate((img1, img2, img3), axis=2).astype(np.float32) / 255.0
        inputs = np.rollaxis(imgs, 2, 0)
        outputs = np.clip(gt_2d, 0, 255).astype(np.int64).reshape(self.width * self.height)
        return inputs, outputs, x, y, vis

    def _read_resized_frame(self, path: str) -> np.ndarray:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Failed to read image frame: {path}")
        if img.shape[0] != self.height or img.shape[1] != self.width:
            img = cv2.resize(img, (self.width, self.height))
        if self.grayscale:
            img = to_grayscale_3ch(img)
        return img

    def _read_resized_gt(self, path_gt: str) -> np.ndarray:
        gt = cv2.imread(path_gt, cv2.IMREAD_UNCHANGED)
        if gt is None:
            raise FileNotFoundError(f"Failed to read ground-truth heatmap: {path_gt}")
        if gt.ndim == 3:
            gt = gt[:, :, 0]
        if gt.shape[0] != self.height or gt.shape[1] != self.width:
            gt = cv2.resize(gt, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        return gt
