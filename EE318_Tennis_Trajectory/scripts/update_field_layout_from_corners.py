"""
Convert measured black-square ArUco corner coordinates (default: top-left) and
physical size_m into exact center_world_m coordinates for field_layout.json.

Strictly aligned with src/calibration_manager.py::compute_marker_corners:
  Corner 0: top-left     local offset [-s/2, 0, -s/2]
  Corner 1: top-right    local offset [+s/2, 0, -s/2]
  Corner 2: bottom-right local offset [+s/2, 0, +s/2]
  Corner 3: bottom-left  local offset [-s/2, 0, +s/2]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PROJ_ROOT = REPO_ROOT / "EE318_Tennis_Trajectory"
if str(PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJ_ROOT))

from src.calibration_manager import compute_marker_corners

CORNER_SPECS = {
    "top-left": (0, (-0.5, -0.5)),
    "top-right": (1, (0.5, -0.5)),
    "bottom-right": (2, (0.5, 0.5)),
    "bottom-left": (3, (-0.5, 0.5)),
}


def corner_to_center(corner_xz, size_m: float, corner_name: str, yaw_deg: float = 0.0):
    """Compute [Xc, 0.0, Zc] from a measured black-square corner and verify round-trip."""
    if corner_name not in CORNER_SPECS:
        raise ValueError(f"Unsupported corner '{corner_name}'. Choose from {list(CORNER_SPECS)}.")
    if size_m <= 0.0:
        raise ValueError(f"size_m must be positive, got {size_m}.")

    corner_idx, (ux, uz) = CORNER_SPECS[corner_name]
    lx = ux * float(size_m)
    lz = uz * float(size_m)
    yaw_rad = float(np.deg2rad(float(yaw_deg)))
    c = float(np.cos(yaw_rad))
    s = float(np.sin(yaw_rad))

    # Matches compute_marker_corners: rot_x = lx*c - lz*s, rot_z = lx*s + lz*c
    rot_x = lx * c - lz * s
    rot_z = lx * s + lz * c

    cx = float(corner_xz[0]) - rot_x
    cz = float(corner_xz[1]) - rot_z
    center = [round(cx, 6), 0.0, round(cz, 6)]

    # Round-trip verification against compute_marker_corners
    corners = compute_marker_corners(center, float(size_m), yaw_rad=yaw_rad)
    reconstructed = corners[corner_idx]
    err = float(np.hypot(reconstructed[0] - corner_xz[0], reconstructed[2] - corner_xz[1]))
    if err > 1e-5:
        raise AssertionError(
            f"Round-trip mismatch for {corner_name}: input={corner_xz}, got={reconstructed[[0, 2]]}, err={err}"
        )
    return center


def parse_marker_arg(spec_str: str):
    """Parse 'id:x,z' into (int_id, (x, z))."""
    if ":" not in spec_str:
        raise ValueError(f"Invalid marker spec '{spec_str}'. Expected 'id:x,z'.")
    id_part, xz_part = spec_str.split(":", 1)
    coords = xz_part.split(",")
    if len(coords) != 2:
        raise ValueError(f"Invalid coordinates in '{spec_str}'. Expected 'id:x,z'.")
    return int(id_part.strip()), (float(coords[0].strip()), float(coords[1].strip()))


def main():
    parser = argparse.ArgumentParser(
        description="Compute marker centers from measured corner coordinates and update field_layout.json."
    )
    parser.add_argument("--size-m", type=float, required=True, help="Measured black-square outer edge length in meters")
    parser.add_argument(
        "--corner",
        choices=list(CORNER_SPECS.keys()),
        default="top-left",
        help="Which black-square corner was measured (default: %(default)s)",
    )
    parser.add_argument("--yaw-deg", type=float, default=0.0, help="Uniform marker yaw in degrees (default: 0.0)")
    parser.add_argument(
        "--markers",
        nargs="+",
        required=True,
        metavar="ID:X,Z",
        help="Use ID 10 top-left as origin, +X right and +Z down the page (meters), e.g., 10:0,0 11:2,0 ...",
    )
    parser.add_argument(
        "--layout-id",
        type=str,
        default="court_v1",
        help="layout_id written to field_layout.json (default: court_v1)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJ_ROOT / "config" / "field_layout.json",
        help="Output field_layout.json path",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print computed layout without overwriting file")
    args = parser.parse_args()

    markers_out = []
    for raw in args.markers:
        mid, corner_xz = parse_marker_arg(raw)
        center = corner_to_center(corner_xz, args.size_m, args.corner, yaw_deg=args.yaw_deg)
        item = {
            "id": mid,
            "size_m": round(float(args.size_m), 6),
            "center_world_m": center,
        }
        if abs(args.yaw_deg) > 1e-9:
            item["yaw_deg"] = float(args.yaw_deg)
        markers_out.append(item)

    payload = {
        "layout_id": args.layout_id,
        "dictionary": "DICT_4X4_50",
        "markers": markers_out,
    }

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if not args.dry_run:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f"[OK] Updated {args.output}")


if __name__ == "__main__":
    main()
