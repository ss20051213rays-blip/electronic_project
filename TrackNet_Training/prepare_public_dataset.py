import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Optional

import cv2

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gt_gen import build_dataset, discover_clips, parse_label_csv  # noqa: E402


DEFAULT_GDRIVE_FILE_ID = "1DQ3ZbvokTsgOq6x-ay6O8U2W4a8e3LFw"


def gdrive_download_url(file_id: str) -> str:
    return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"


def is_valid_zip(zip_path: Path) -> bool:
    if not zip_path.is_file() or zip_path.stat().st_size < 1024:
        return False
    with open(zip_path, "rb") as f:
        magic = f.read(4)
    if magic[:2] != b"PK":
        return False
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            return len(zf.namelist()) > 0
    except zipfile.BadZipFile:
        return False


def _looks_like_html(path: Path) -> bool:
    if not path.is_file():
        return False
    with open(path, "rb") as f:
        head = f.read(256).lstrip().lower()
    return head.startswith(b"<html") or head.startswith(b"<!doctype")


def download_dataset_zip(
    dest_zip: Path,
    file_id: str = DEFAULT_GDRIVE_FILE_ID,
    url: Optional[str] = None,
) -> Path:
    dest_zip = Path(dest_zip)
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    target_url = url or gdrive_download_url(file_id)

    if dest_zip.exists():
        if is_valid_zip(dest_zip):
            print(f"[download] Valid zip already present: {dest_zip} ({dest_zip.stat().st_size / 1e9:.2f} GB)")
            return dest_zip
        if _looks_like_html(dest_zip):
            print("[download] Removing stale HTML error file from previous attempt...")
            dest_zip.unlink()

    curl_bin = shutil.which("curl")
    if curl_bin:
        print(f"[download] Fetching {target_url} -> {dest_zip} via curl (resumable)...")
        cmd = [
            curl_bin,
            "-L",
            "-C",
            "-",
            "--fail",
            "--retry",
            "3",
            "--connect-timeout",
            "20",
            "-o",
            str(dest_zip),
            target_url,
        ]
        res = subprocess.run(cmd)
        if res.returncode != 0:
            raise RuntimeError(f"curl download failed with exit code {res.returncode}")
    else:
        print(f"[download] Fetching {target_url} -> {dest_zip} via urllib...")
        with urllib.request.urlopen(target_url, timeout=60) as resp, open(dest_zip, "wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=1024 * 1024)

    if _looks_like_html(dest_zip):
        raise RuntimeError(
            f"Downloaded HTML instead of ZIP (likely Google Drive quota or access wall) at {dest_zip}."
        )
    if not is_valid_zip(dest_zip):
        raise RuntimeError(f"Downloaded file is not a valid ZIP archive: {dest_zip}")

    print(f"[download] Verified ZIP archive: {dest_zip} ({dest_zip.stat().st_size / 1e9:.2f} GB)")
    return dest_zip


def resolve_extracted_dataset_root(extract_root: Path) -> Path:
    """Locate the directory containing game*/Clip*/Label.csv after extraction."""
    extract_root = Path(extract_root)
    candidates = [
        extract_root,
        extract_root / "Dataset",
        extract_root / "Dataset" / "Dataset",
    ]
    for cand in candidates:
        if cand.is_dir() and any((p / "Label.csv").is_file() for d in cand.iterdir() if d.is_dir() for p in d.iterdir() if p.is_dir()):
            return cand
    # Fallback recursive search for Label.csv depth <= 3
    for label_file in extract_root.rglob("Label.csv"):
        # label_file = <root>/<game>/<clip>/Label.csv
        if len(label_file.relative_to(extract_root).parts) >= 3:
            return label_file.parent.parent.parent
    return extract_root


def extract_dataset_zip(zip_path: Path, extract_root: Path, force: bool = False) -> Path:
    zip_path = Path(zip_path)
    extract_root = Path(extract_root)
    if not is_valid_zip(zip_path):
        raise RuntimeError(f"Cannot extract invalid zip: {zip_path}")

    existing_root = resolve_extracted_dataset_root(extract_root) if extract_root.exists() else None
    if existing_root and not force:
        clips = discover_clips(existing_root)
        if clips:
            print(f"[extract] Existing extracted dataset found at {existing_root} ({len(clips)} clips). Skipping.")
            return existing_root

    extract_root.mkdir(parents=True, exist_ok=True)
    print(f"[extract] Extracting {zip_path} -> {extract_root} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt ZIP entry detected: {bad}")
        for member in zf.infolist():
            # Skip macOS metadata clutter if present
            if "__MACOSX" in member.filename or member.filename.endswith(".DS_Store"):
                continue
            zf.extract(member, extract_root)

    resolved = resolve_extracted_dataset_root(extract_root)
    print(f"[extract] Resolved dataset root: {resolved}")
    return resolved


def audit_dataset(dataset_dir: Path, report_path: Optional[Path] = None, sample_img_check: int = 40) -> Dict:
    dataset_dir = Path(dataset_dir)
    clips = discover_clips(dataset_dir, source_name="public_tracknet")
    if not clips:
        raise RuntimeError(f"No clips with Label.csv discovered under {dataset_dir}")

    games = sorted({c["group"] for c in clips})
    vis_counts: Dict[str, int] = {}
    total_rows = 0
    missing_images = 0
    nan_pos_rows = 0
    resolutions = set()
    sampled = 0

    for clip in clips:
        rows = parse_label_csv(clip["label_csv"])
        total_rows += len(rows)
        for idx, r in enumerate(rows):
            vkey = str(r["vis"])
            vis_counts[vkey] = vis_counts.get(vkey, 0) + 1
            if r["vis"] > 0 and (r["x"] is None or r["y"] is None):
                nan_pos_rows += 1
            img_path = clip["clip_dir"] / r["file_name"]
            if not img_path.is_file():
                missing_images += 1
            elif sampled < sample_img_check and idx == 0:
                img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if img is not None:
                    h, w = img.shape[:2]
                    resolutions.add(f"{w}x{h}")
                    sampled += 1

    report = {
        "dataset_dir": str(dataset_dir.resolve()),
        "num_games": len(games),
        "games": games,
        "num_clips": len(clips),
        "total_rows": total_rows,
        "visibility_counts": vis_counts,
        "missing_images": missing_images,
        "corrupt_positive_nan_rows": nan_pos_rows,
        "sampled_resolutions": sorted(resolutions),
    }

    if report_path is not None:
        report_path = Path(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, mode="w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[audit] Report written to {report_path}")

    print(f"[audit] Summary: games={len(games)}, clips={len(clips)}, rows={total_rows}, missing_imgs={missing_images}, res={sorted(resolutions)}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Download, verify, and pre-stage public TrackNet dataset.")
    parser.add_argument("--file-id", type=str, default=DEFAULT_GDRIVE_FILE_ID, help="Google Drive file ID")
    parser.add_argument("--url", type=str, default=None, help="Optional explicit ZIP URL")
    parser.add_argument(
        "--zip-path",
        type=str,
        default=str(SCRIPT_DIR / "datasets" / "raw_public" / "Dataset.zip"),
        help="Destination path for Dataset.zip",
    )
    parser.add_argument(
        "--extract-dir",
        type=str,
        default=str(SCRIPT_DIR / "datasets" / "raw_public"),
        help="Extraction root directory",
    )
    parser.add_argument(
        "--gt-output",
        type=str,
        default=str(SCRIPT_DIR / "datasets" / "trackNet_public_gray"),
        help="Output folder for pre-generated public GT heatmaps and split CSVs",
    )
    parser.add_argument("--download", action="store_true", help="Download Dataset.zip if missing")
    parser.add_argument("--extract", action="store_true", help="Extract Dataset.zip")
    parser.add_argument("--audit", action="store_true", help="Audit extracted dataset integrity")
    parser.add_argument("--generate-gt", action="store_true", help="Generate GT heatmaps & clip-split CSVs")
    parser.add_argument("--train-rate", type=float, default=0.85, help="Clip-level train split ratio")
    parser.add_argument("--force-extract", action="store_true", help="Re-extract even if already extracted")
    args = parser.parse_args()

    if not any((args.download, args.extract, args.audit, args.generate_gt)):
        args.download = args.extract = args.audit = True

    zip_path = Path(args.zip_path)
    extract_dir = Path(args.extract_dir)

    if args.download:
        download_dataset_zip(zip_path, file_id=args.file_id, url=args.url)

    dataset_root = resolve_extracted_dataset_root(extract_dir)
    if args.extract:
        dataset_root = extract_dataset_zip(zip_path, extract_dir, force=args.force_extract)

    if args.audit:
        audit_dataset(dataset_root, report_path=extract_dir / "audit_report.json")

    if args.generate_gt:
        summary = build_dataset(
            sources=[("public_tracknet", dataset_root)],
            path_output=Path(args.gt_output),
            train_rate=args.train_rate,
            skip_existing=True,
        )
        print(f"[generate-gt] Summary: {summary}")


if __name__ == "__main__":
    main()
