import argparse
import csv
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


CSV_FIELDNAMES = [
    "path1",
    "path2",
    "path3",
    "gt_path",
    "x-coordinate",
    "y-coordinate",
    "status",
    "visibility",
    "source",
]


def gaussian_kernel(size: int, variance: float) -> np.ndarray:
    x, y = np.mgrid[-size : size + 1, -size : size + 1]
    return np.exp(-(x ** 2 + y ** 2) / float(2.0 * variance))


def create_gaussian(size: int, variance: float) -> np.ndarray:
    kernel = gaussian_kernel(size, variance)
    center_val = kernel[size, size]
    kernel = kernel * (255.0 / center_val)
    return np.clip(kernel, 0, 255).astype(np.uint8)


def draw_gaussian_heatmap(
    width: int,
    height: int,
    x: Optional[float],
    y: Optional[float],
    kernel: np.ndarray,
    vis: int = 1,
) -> np.ndarray:
    """Create single-channel uint8 Gaussian heatmap centered at (x, y) if visible."""
    heatmap = np.zeros((height, width), dtype=np.uint8)
    if vis <= 0 or x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
        return heatmap

    cx = int(round(x))
    cy = int(round(y))
    size = kernel.shape[0] // 2

    x0 = cx - size
    x1 = cx + size + 1
    y0 = cy - size
    y1 = cy + size + 1

    dx0 = max(0, x0)
    dx1 = min(width, x1)
    dy0 = max(0, y0)
    dy1 = min(height, y1)

    if dx0 < dx1 and dy0 < dy1:
        kx0 = dx0 - x0
        kx1 = kx0 + (dx1 - dx0)
        ky0 = dy0 - y0
        ky1 = ky0 + (dy1 - dy0)
        heatmap[dy0:dy1, dx0:dx1] = kernel[ky0:ky1, kx0:kx1]

    return heatmap


def _parse_int(val, default: int = 0) -> int:
    if val is None:
        return default
    s = str(val).strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return default
    try:
        return int(float(s))
    except ValueError:
        return default


def _parse_float(val) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def parse_label_csv(label_csv: Path) -> List[Dict]:
    """Parse one Label.csv without pandas, safely handling empty/NaN coordinates."""
    rows: List[Dict] = []
    with open(label_csv, mode="r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            row = {k.strip(): v for k, v in raw.items() if k is not None}
            file_name = str(row.get("file name", "")).strip()
            if not file_name:
                continue
            vis = _parse_int(row.get("visibility"), default=0)
            x = _parse_float(row.get("x-coordinate"))
            y = _parse_float(row.get("y-coordinate"))
            status = _parse_int(row.get("status"), default=0)
            if vis > 0 and (x is None or y is None):
                # Corrupt positive row without coordinates -> exclude cleanly
                vis = -1
            rows.append(
                {
                    "file_name": file_name,
                    "vis": vis,
                    "x": x,
                    "y": y,
                    "status": status,
                }
            )
    return rows


def discover_clips(input_dir: Path, source_name: str = "public_tracknet") -> List[Dict]:
    """
    Discover clip directories containing Label.csv under either:
      - <input_dir>/<game>/<clip>/Label.csv
      - <input_dir>/<clip>/Label.csv
    """
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input dataset directory not found: {input_dir}")

    clips: List[Dict] = []
    for entry in sorted(input_dir.iterdir(), key=lambda p: p.name):
        if entry.name.startswith(".") or not entry.is_dir():
            continue
        direct_label = entry / "Label.csv"
        if direct_label.is_file():
            clips.append(
                {
                    "source": source_name,
                    "group": "_root",
                    "clip": entry.name,
                    "clip_dir": entry,
                    "rel_dir": Path(entry.name),
                    "label_csv": direct_label,
                }
            )
            continue

        for sub in sorted(entry.iterdir(), key=lambda p: p.name):
            if sub.name.startswith(".") or not sub.is_dir():
                continue
            sub_label = sub / "Label.csv"
            if sub_label.is_file():
                clips.append(
                    {
                        "source": source_name,
                        "group": entry.name,
                        "clip": sub.name,
                        "clip_dir": sub,
                        "rel_dir": Path(entry.name) / sub.name,
                        "label_csv": sub_label,
                    }
                )
    return clips


def split_clips(
    clips: Sequence[Dict],
    train_rate: float = 0.8,
    val_games: Optional[Sequence[str]] = None,
    val_clips: Optional[Sequence[str]] = None,
    seed: int = 42,
    force_train_sources: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Split discovered clips into (train_clips, val_clips) strictly at clip level
    so consecutive frames from the same clip/throw never leak across splits.
    """
    val_games_set = {g.strip() for g in (val_games or []) if g.strip()}
    val_clips_set = {c.strip() for c in (val_clips or []) if c.strip()}
    force_train_set = {s.strip() for s in (force_train_sources or []) if s.strip()}

    train_clips: List[Dict] = []
    val_out: List[Dict] = []
    remaining_by_source: Dict[str, List[Dict]] = {}

    for clip in clips:
        clip_key = f"{clip['group']}/{clip['clip']}"
        if clip["group"] in val_games_set or clip["clip"] in val_clips_set or clip_key in val_clips_set:
            val_out.append(clip)
        elif clip["source"] in force_train_set:
            train_clips.append(clip)
        else:
            remaining_by_source.setdefault(clip["source"], []).append(clip)

    rng = random.Random(seed)
    for _, src_clips in sorted(remaining_by_source.items()):
        if val_games_set or val_clips_set:
            train_clips.extend(src_clips)
            continue

        shuffled = list(src_clips)
        rng.shuffle(shuffled)
        n = len(shuffled)
        if n == 1:
            if train_rate <= 0.0:
                val_out.extend(shuffled)
            else:
                train_clips.extend(shuffled)
            continue

        if train_rate >= 1.0:
            train_clips.extend(shuffled)
        elif train_rate <= 0.0:
            val_out.extend(shuffled)
        else:
            n_val = max(1, int(round(n * (1.0 - train_rate))))
            n_val = min(n - 1, n_val)
            val_out.extend(shuffled[:n_val])
            train_clips.extend(shuffled[n_val:])

    return train_clips, val_out


def link_source_images(source_root: Path, dest_dir: Path) -> None:
    """Create symlink (or Windows junction) from dest_dir -> source_root."""
    source_abs = Path(source_root).resolve()
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    if dest_dir.exists() or dest_dir.is_symlink():
        return
    try:
        os.symlink(str(source_abs), str(dest_dir), target_is_directory=True)
        return
    except OSError:
        if sys.platform.startswith("win"):
            subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(dest_dir), str(source_abs)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return
        raise


def build_dataset(
    sources: Sequence[Tuple[str, Path]],
    path_output: Path,
    size: int = 20,
    variance: float = 10.0,
    width: int = 1280,
    height: int = 720,
    train_rate: float = 0.8,
    val_games: Optional[Sequence[str]] = None,
    val_clips: Optional[Sequence[str]] = None,
    force_train_sources: Optional[Sequence[str]] = None,
    seed: int = 42,
    skip_existing: bool = False,
) -> Dict:
    """Generate Gaussian GT heatmaps and clip-split labels_train.csv / labels_val.csv."""
    path_output = Path(path_output)
    path_output.mkdir(parents=True, exist_ok=True)
    kernel = create_gaussian(size, variance)

    all_clips: List[Dict] = []
    for source_name, src_root in sources:
        src_root = Path(src_root)
        link_source_images(src_root, path_output / "images" / source_name)
        src_clips = discover_clips(src_root, source_name=source_name)
        all_clips.extend(src_clips)

    if not all_clips:
        raise RuntimeError("No clips containing Label.csv were found in the supplied input directories.")

    train_clips, val_clips_split = split_clips(
        all_clips,
        train_rate=train_rate,
        val_games=val_games,
        val_clips=val_clips,
        seed=seed,
        force_train_sources=force_train_sources,
    )

    split_map = {}
    for c in train_clips:
        split_map[(c["source"], c["group"], c["clip"])] = "train"
    for c in val_clips_split:
        split_map[(c["source"], c["group"], c["clip"])] = "val"

    train_rows: List[Dict] = []
    val_rows: List[Dict] = []
    stats = {
        "total_clips": len(all_clips),
        "train_clips": len(train_clips),
        "val_clips": len(val_clips_split),
        "generated_gts": 0,
        "skipped_existing_gts": 0,
        "excluded_negative_vis": 0,
        "missing_images": 0,
        "train_samples": 0,
        "val_samples": 0,
    }

    for clip in all_clips:
        source_name = clip["source"]
        rel_dir = clip["rel_dir"]
        clip_dir = clip["clip_dir"]
        split = split_map[(source_name, clip["group"], clip["clip"])]

        gt_clip_dir = path_output / "gts" / source_name / rel_dir
        gt_clip_dir.mkdir(parents=True, exist_ok=True)

        rows = parse_label_csv(clip["label_csv"])
        gt_rel_paths: List[str] = []
        img_rel_paths: List[str] = []

        for r in rows:
            fn = r["file_name"]
            gt_name = f"{Path(fn).stem}.png"
            gt_file = gt_clip_dir / gt_name
            gt_rel = (Path("gts") / source_name / rel_dir / gt_name).as_posix()
            img_rel = (Path("images") / source_name / rel_dir / fn).as_posix()
            gt_rel_paths.append(gt_rel)
            img_rel_paths.append(img_rel)

            if r["vis"] < 0:
                continue

            if skip_existing and gt_file.exists() and gt_file.stat().st_size > 0:
                stats["skipped_existing_gts"] += 1
            else:
                hm = draw_gaussian_heatmap(width, height, r["x"], r["y"], kernel, vis=r["vis"])
                cv2.imwrite(str(gt_file), hm)
                stats["generated_gts"] += 1

        for idx in range(2, len(rows)):
            target = rows[idx]
            if target["vis"] < 0:
                stats["excluded_negative_vis"] += 1
                continue

            p1 = clip_dir / rows[idx]["file_name"]
            p2 = clip_dir / rows[idx - 1]["file_name"]
            p3 = clip_dir / rows[idx - 2]["file_name"]
            gt_abs = path_output / gt_rel_paths[idx]
            if not (p1.is_file() and p2.is_file() and p3.is_file() and gt_abs.is_file()):
                stats["missing_images"] += 1
                continue

            sample = {
                "path1": img_rel_paths[idx],
                "path2": img_rel_paths[idx - 1],
                "path3": img_rel_paths[idx - 2],
                "gt_path": gt_rel_paths[idx],
                "x-coordinate": "" if target["x"] is None else f"{target['x']:.2f}",
                "y-coordinate": "" if target["y"] is None else f"{target['y']:.2f}",
                "status": str(target["status"]),
                "visibility": str(target["vis"]),
                "source": source_name,
            }
            if split == "train":
                train_rows.append(sample)
            else:
                val_rows.append(sample)

    rng = random.Random(seed)
    rng.shuffle(train_rows)

    for fname, data_rows in (("labels_train.csv", train_rows), ("labels_val.csv", val_rows)):
        out_csv = path_output / fname
        with open(out_csv, mode="w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDNAMES, lineterminator="\n")
            writer.writeheader()
            writer.writerows(data_rows)

    stats["train_samples"] = len(train_rows)
    stats["val_samples"] = len(val_rows)
    return stats


def _parse_extra_sources(extra_args: Optional[Sequence[str]]) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    if not extra_args:
        return out
    for idx, item in enumerate(extra_args):
        if "=" in item:
            name, raw_path = item.split("=", 1)
            out.append((name.strip(), Path(raw_path.strip())))
        else:
            p = Path(item.strip())
            out.append((p.name or f"extra_{idx}", p))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate TrackNet Gaussian GT heatmaps and leak-free clip-level train/val CSVs."
    )
    parser.add_argument("--path_input", type=str, required=True, help="Primary input dataset root folder")
    parser.add_argument("--source_name", type=str, default="public_tracknet", help="Source tag for primary input")
    parser.add_argument(
        "--extra_input",
        action="append",
        default=[],
        help="Additional dataset root (either PATH or NAME=PATH), repeatable for mixed training",
    )
    parser.add_argument("--path_output", type=str, required=True, help="Output folder (e.g. ./datasets/trackNet)")
    parser.add_argument("--size", type=int, default=20, help="Gaussian kernel half-size")
    parser.add_argument("--variance", type=float, default=10.0, help="Gaussian variance")
    parser.add_argument("--width", type=int, default=1280, help="Input image width")
    parser.add_argument("--height", type=int, default=720, help="Input image height")
    parser.add_argument("--train_rate", type=float, default=0.8, help="Clip-level train split ratio")
    parser.add_argument("--val_games", type=str, default="", help="Comma-separated game names assigned to val")
    parser.add_argument("--val_clips", type=str, default="", help="Comma-separated clip or game/clip names for val")
    parser.add_argument(
        "--force_train_sources",
        type=str,
        default="",
        help="Comma-separated source tags always routed to train (e.g. mono_self when external human val is used)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed for clip split")
    parser.add_argument("--skip_existing", action="store_true", help="Reuse existing GT PNG files")
    args = parser.parse_args()

    sources: List[Tuple[str, Path]] = [(args.source_name, Path(args.path_input))]
    sources.extend(_parse_extra_sources(args.extra_input))

    val_games = [x for x in args.val_games.split(",") if x.strip()] if args.val_games else None
    val_clips = [x for x in args.val_clips.split(",") if x.strip()] if args.val_clips else None
    force_train = [x for x in args.force_train_sources.split(",") if x.strip()] if args.force_train_sources else None

    summary = build_dataset(
        sources=sources,
        path_output=Path(args.path_output),
        size=args.size,
        variance=args.variance,
        width=args.width,
        height=args.height,
        train_rate=args.train_rate,
        val_games=val_games,
        val_clips=val_clips,
        force_train_sources=force_train,
        seed=args.seed,
        skip_existing=args.skip_existing,
    )
    print(f"[gt_gen] Done: {summary}")
