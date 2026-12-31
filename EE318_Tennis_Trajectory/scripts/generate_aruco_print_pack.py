"""
Generate ultra-HD lossless DICT_4X4_50 ArUco markers (ID 10~15), independent
verification target V1, manifest metadata, and an A4 print-ready Word document.

Usage:
  Step 1 (tennis env with OpenCV):
    /Users/user/miniconda3/envs/tennis/bin/python EE318_Tennis_Trajectory/scripts/generate_aruco_print_pack.py --mode markers

  Step 2 (base env with python-docx):
    /Users/user/miniconda3/bin/python EE318_Tennis_Trajectory/scripts/generate_aruco_print_pack.py --mode docx
"""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PROJ_ROOT = REPO_ROOT / "EE318_Tennis_Trajectory"
DEFAULT_OUT_DIR = PROJ_ROOT / "data" / "aruco_markers"
DEFAULT_LAYOUT_PATH = PROJ_ROOT / "config" / "field_layout.json"
DEFAULT_DOCX_NAME = "ArUco标定打印包_DICT_4X4_50_ID10-15.docx"
DEFAULT_DESKTOP_DOCX = Path.home() / "Desktop" / DEFAULT_DOCX_NAME

MARKER_SPECS = [
    {"index": 1, "id": 10, "filename": "aruco_01_id10.png", "recommended_center_world_m": [0.075, 0.0, 0.075]},
    {"index": 2, "id": 11, "filename": "aruco_02_id11.png", "recommended_center_world_m": [2.075, 0.0, 0.075]},
    {"index": 3, "id": 12, "filename": "aruco_03_id12.png", "recommended_center_world_m": [0.075, 0.0, 3.075]},
    {"index": 4, "id": 13, "filename": "aruco_04_id13.png", "recommended_center_world_m": [2.075, 0.0, 3.075]},
    {"index": 5, "id": 14, "filename": "aruco_05_id14.png", "recommended_center_world_m": [1.075, 0.0, 1.575]},
    {"index": 6, "id": 15, "filename": "aruco_06_id15.png", "recommended_center_world_m": [1.075, 0.0, 4.575]},
]

DICT_NAME = "DICT_4X4_50"
IMAGE_PX = 2400
NOMINAL_SIZE_M = 0.150
NOMINAL_SIZE_MM = 150.0
V1_FILENAME = "verification_target_v1.png"
V1_SIZE_MM = 120.0


def load_recommended_centers(layout_path: Path):
    """Load recommended marker centers from field_layout.json if present."""
    centers = {spec["id"]: spec["recommended_center_world_m"] for spec in MARKER_SPECS}
    if layout_path.exists():
        try:
            with open(layout_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for item in data.get("markers", []):
                mid = int(item["id"])
                if mid in centers and "center_world_m" in item:
                    x, y, z = item["center_world_m"]
                    # Keep the measured top-left fixed for the nominal print size.
                    shift = (NOMINAL_SIZE_M - float(item.get("size_m", NOMINAL_SIZE_M))) / 2
                    centers[mid] = [round(x + shift, 6), y, round(z + shift, 6)]
        except Exception:
            pass
    return centers


def generate_markers(out_dir: Path, layout_path: Path):
    """Generate 2400x2400 lossless ArUco PNGs + V1 target and round-trip verify."""
    import cv2
    import numpy as np

    sys.path.insert(0, str(PROJ_ROOT))
    from src.calibrate import detect_aruco_markers, get_aruco_detector

    out_dir.mkdir(parents=True, exist_ok=True)
    detector, aruco_dict, parameters = get_aruco_detector(DICT_NAME)
    centers_map = load_recommended_centers(layout_path)

    manifest_markers = []
    for spec in MARKER_SPECS:
        marker_id = spec["id"]
        idx = spec["index"]
        out_path = out_dir / spec["filename"]

        marker_img = cv2.aruco.generateImageMarker(aruco_dict, marker_id, IMAGE_PX, borderBits=1)
        ok = cv2.imwrite(str(out_path), marker_img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        if not ok:
            raise RuntimeError(f"Failed to write marker PNG: {out_path}")

        # Round-trip verify with quiet zone border (400 px = 1 bit cell)
        read_back = cv2.imread(str(out_path), cv2.IMREAD_GRAYSCALE)
        if read_back is None or read_back.shape != (IMAGE_PX, IMAGE_PX):
            raise RuntimeError(f"Read-back shape mismatch for {out_path}")

        padded = cv2.copyMakeBorder(
            read_back, 400, 400, 400, 400, cv2.BORDER_CONSTANT, value=255
        )
        corners, ids, _ = detect_aruco_markers(padded, detector, aruco_dict, parameters)
        if ids is None or len(ids) != 1 or int(ids[0]) != marker_id:
            raise AssertionError(
                f"Round-trip verification failed for ID {marker_id}: detected ids={ids}"
            )
        if len(corners) != 1 or corners[0].reshape(4, 2).shape != (4, 2):
            raise AssertionError(f"Round-trip corner verification failed for ID {marker_id}")

        manifest_markers.append(
            {
                "number": f"#{idx}",
                "index": idx,
                "id": marker_id,
                "dictionary": DICT_NAME,
                "filename": spec["filename"],
                "path": str(out_path),
                "image_px": [IMAGE_PX, IMAGE_PX],
                "nominal_size_m": NOMINAL_SIZE_M,
                "nominal_size_mm": NOMINAL_SIZE_MM,
                "recommended_center_world_m": centers_map[marker_id],
                "default_yaw_rad": 0.0,
                "roundtrip_verified": True,
            }
        )
        print(f"[OK] #{idx} ID {marker_id} -> {out_path.name} ({IMAGE_PX}x{IMAGE_PX}, round-trip PASS)")

    # Generate independent ground verification target V1 (crosshair + concentric circles, no black square)
    v1_img = np.full((IMAGE_PX, IMAGE_PX), 255, dtype=np.uint8)
    c = IMAGE_PX // 2
    # Thin outer ring and inner ring
    cv2.circle(v1_img, (c, c), 900, 0, thickness=8, lineType=cv2.LINE_AA)
    cv2.circle(v1_img, (c, c), 420, 0, thickness=6, lineType=cv2.LINE_AA)
    # Full crosshair lines with a small gap near center, plus crisp 4px center dot
    gap = 60
    arm = 1080
    cv2.line(v1_img, (c - arm, c), (c - gap, c), 0, thickness=8, lineType=cv2.LINE_AA)
    cv2.line(v1_img, (c + gap, c), (c + arm, c), 0, thickness=8, lineType=cv2.LINE_AA)
    cv2.line(v1_img, (c, c - arm), (c, c - gap), 0, thickness=8, lineType=cv2.LINE_AA)
    cv2.line(v1_img, (c, c + gap), (c, c + arm), 0, thickness=8, lineType=cv2.LINE_AA)
    cv2.circle(v1_img, (c, c), 10, 0, thickness=-1, lineType=cv2.LINE_AA)

    v1_path = out_dir / V1_FILENAME
    if not cv2.imwrite(str(v1_path), v1_img):
        raise RuntimeError(f"Failed to write verification target PNG: {v1_path}")

    # Confirm ArUco detector does NOT false-trigger on V1
    _, v1_ids, _ = detect_aruco_markers(v1_img, detector, aruco_dict, parameters)
    if v1_ids is not None and len(v1_ids) > 0:
        raise AssertionError(f"V1 verification target falsely detected as ArUco: {v1_ids}")
    print(f"[OK] #V1 -> {v1_path.name} ({IMAGE_PX}x{IMAGE_PX}, zero ArUco false-trigger PASS)")

    manifest = {
        "dictionary": DICT_NAME,
        "nominal_size_m": NOMINAL_SIZE_M,
        "nominal_size_mm": NOMINAL_SIZE_MM,
        "image_px": [IMAGE_PX, IMAGE_PX],
        "orientation_convention": {
            "yaw_rad": 0.0,
            "top_edge": "-Zw",
            "bottom_edge": "+Zw",
            "left_edge": "-Xw",
            "right_edge": "+Xw",
            "ground_plane": "Yw = 0 (+Yw up)",
        },
        "markers": manifest_markers,
        "verification_target": {
            "number": "#V1",
            "filename": V1_FILENAME,
            "path": str(v1_path),
            "nominal_size_mm": V1_SIZE_MM,
            "image_px": [IMAGE_PX, IMAGE_PX],
        },
    }
    manifest_path = out_dir / "markers_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[OK] Manifest saved to {manifest_path}")


def _set_run_font(run, font_name="PingFang SC", size_pt=11, bold=False, color_rgb=None):
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor

    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.bold = bold
    if color_rgb is not None:
        run.font.color.rgb = RGBColor(*color_rgb)
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        from docx.oxml import OxmlElement
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), font_name)
    rFonts.set(qn("w:hAnsi"), font_name)
    rFonts.set(qn("w:eastAsia"), font_name)


def _add_centered_line(doc, text, size_pt=11, bold=False, color_rgb=(0, 0, 0), space_before_pt=0, space_after_pt=4):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(space_before_pt)
    p.paragraph_format.space_after = Pt(space_after_pt)
    p.paragraph_format.line_spacing = 1.15
    run = p.add_run(text)
    _set_run_font(run, size_pt=size_pt, bold=bold, color_rgb=color_rgb)
    return p


def _add_left_line(doc, text, size_pt=10.5, bold=False, color_rgb=(0, 0, 0), space_before_pt=0, space_after_pt=4):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(space_before_pt)
    p.paragraph_format.space_after = Pt(space_after_pt)
    p.paragraph_format.line_spacing = 1.2
    run = p.add_run(text)
    _set_run_font(run, size_pt=size_pt, bold=bold, color_rgb=color_rgb)
    return p


def _style_table(table, font_size_pt=9.5):
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt

    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row_idx, row in enumerate(table.rows):
        for cell in row.cells:
            for p in cell.paragraphs:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
                for run in p.runs:
                    _set_run_font(run, size_pt=font_size_pt, bold=(row_idx == 0))


def generate_docx(out_dir: Path, desktop_docx: Path):
    """Build print-ready A4 Word document on Desktop and backup copy in project."""
    import shutil
    from docx import Document
    from docx.shared import Cm, Mm

    manifest_path = out_dir / "markers_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. Run --mode markers in tennis env first."
        )
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    doc = Document()
    section = doc.sections[0]
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = Mm(15)
    section.bottom_margin = Mm(15)
    section.left_margin = Mm(15)
    section.right_margin = Mm(15)

    # Pages 1-6: ArUco Markers #1..#6 (ID 10..15)
    for m in manifest["markers"]:
        img_path = Path(m["path"])
        if not img_path.exists():
            raise FileNotFoundError(f"Missing marker image: {img_path}")

        cx, cy, cz = m["recommended_center_world_m"]
        cx -= NOMINAL_SIZE_M / 2
        cz -= NOMINAL_SIZE_M / 2
        _add_centered_line(
            doc,
            f"编号 {m['number']}  |  ArUco ID {m['id']}",
            size_pt=20,
            bold=True,
            color_rgb=(15, 23, 42),
            space_before_pt=2,
            space_after_pt=4,
        )
        _add_centered_line(
            doc,
            f"字典: {m['dictionary']}   |   标称黑框边长: {m['nominal_size_mm']:.1f} mm ({m['nominal_size_m']:.3f} m)   |   打印缩放: 100% 实际大小",
            size_pt=10.5,
            bold=False,
            color_rgb=(55, 65, 81),
            space_before_pt=0,
            space_after_pt=6,
        )
        _add_centered_line(
            doc,
            "▲  上边沿朝向 -Z_w 方向（默认 yaw = 0°）  ▲",
            size_pt=11.5,
            bold=True,
            color_rgb=(30, 64, 175),
            space_before_pt=2,
            space_after_pt=56,  # ~20mm clean white quiet zone above marker
        )

        # Exact 15.0 cm x 15.0 cm marker image, centered, no border/frame
        p_img = doc.add_paragraph()
        p_img.alignment = 1  # WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_before = 0
        p_img.paragraph_format.space_after = 0
        run_img = p_img.add_run()
        run_img.add_picture(str(img_path), width=Cm(15.0), height=Cm(15.0))

        _add_centered_line(
            doc,
            "◄  -X_w 方向          中心 (X_w, 0, Z_w)          +X_w 方向  ►",
            size_pt=11,
            bold=True,
            color_rgb=(30, 64, 175),
            space_before_pt=50,  # ~18mm clean white quiet zone below marker
            space_after_pt=4,
        )
        _add_centered_line(
            doc,
            "▼  下边沿朝向 +Z_w 方向  ▼",
            size_pt=11.5,
            bold=True,
            color_rgb=(30, 64, 175),
            space_before_pt=0,
            space_after_pt=8,
        )
        _add_centered_line(
            doc,
            f"建议左上角: ({cx:.2f}, {cy:.2f}, {cz:.2f}) m   |   钢尺实测黑框边长: ________ mm",
            size_pt=10,
            bold=False,
            color_rgb=(31, 41, 55),
            space_before_pt=2,
            space_after_pt=2,
        )
        _add_centered_line(
            doc,
            "黑框左上角: (________, 0, ________) m   |   10 号左上角为原点，向右 +X，向下 +Z",
            size_pt=9.5,
            bold=False,
            color_rgb=(31, 41, 55),
            space_before_pt=0,
            space_after_pt=0,
        )
        doc.add_page_break()

    # Page 7: Independent Ground Verification Target #V1
    v1 = manifest["verification_target"]
    v1_path = Path(v1["path"])
    if not v1_path.exists():
        raise FileNotFoundError(f"Missing V1 image: {v1_path}")

    _add_centered_line(
        doc,
        "编号 #V1  |  独立地面验证点靶纸（不参与 PnP 解算）",
        size_pt=18,
        bold=True,
        color_rgb=(15, 23, 42),
        space_before_pt=6,
        space_after_pt=6,
    )
    _add_centered_line(
        doc,
        "用途：在 A / B / C 三机位下通过交叉视线反求地面世界坐标，检验阶段 3 门禁误差 < 5 cm",
        size_pt=10.5,
        bold=False,
        color_rgb=(55, 65, 81),
        space_before_pt=0,
        space_after_pt=60,
    )

    p_v1 = doc.add_paragraph()
    p_v1.alignment = 1
    p_v1.paragraph_format.space_before = 0
    p_v1.paragraph_format.space_after = 0
    p_v1.add_run().add_picture(str(v1_path), width=Cm(12.0), height=Cm(12.0))

    _add_centered_line(
        doc,
        "靶心即为独立地面验证点中心（平放于地面 Y_w = 0，确保三机位均清晰可见且勿遮挡 ArUco #1~#6）",
        size_pt=10.5,
        bold=True,
        color_rgb=(30, 64, 175),
        space_before_pt=56,
        space_after_pt=10,
    )
    _add_centered_line(
        doc,
        "相对 10 号黑框左上角的靶心坐标 (X_v, 0, Z_v):  ( ________ ,  0.000 ,  ________ ) m",
        size_pt=11.5,
        bold=True,
        color_rgb=(15, 23, 42),
        space_before_pt=4,
        space_after_pt=0,
    )
    doc.add_page_break()

    # Page 8: Print Guide & Field Calibration Log Sheet
    _add_centered_line(
        doc,
        "阶段 3 实地 ArUco 外参标定 — 打印须知与现场记录表",
        size_pt=15,
        bold=True,
        color_rgb=(15, 23, 42),
        space_before_pt=0,
        space_after_pt=8,
    )

    _add_left_line(doc, "一、打印与张贴要求（必看）", size_pt=11.5, bold=True, color_rgb=(30, 64, 175), space_after_pt=3)
    instructions = [
        "1. 纸张与缩放：使用 A4 纸张（210×297 mm）纵向单面打印；打印对话框务必选「100% / 实际大小 / 无缩放」，严禁勾选「缩放以适应纸张」。",
        "2. 材质建议：推荐哑光 A4 纸（或贴于硬纸板/雪弗板上保持平整）；避免使用亮面相纸或透明胶带直接覆盖黑色图案区，防止反光。",
        "3. 静区留白：黑色外框四周已保留 >= 30 mm 纯白静区，裁剪或固定时至少保留 25 mm 完整白边，不要贴近黑框裁剪或压遮黑边。",
        "4. 用钢尺量黑框外沿边长（标称 150.0 mm）。以 10 号黑框左上角为原点，按纸面向右 +X、向下 +Z，记录各黑框左上角和 V1 靶心坐标（米）。",
        "5. 地面朝向与机位：所有标志点平放于地面 Y_w = 0，上边沿（▲）统一朝向 -Z_w，右边沿（►）朝向 +X_w；三脚架务必架高至 1.0 ~ 2.2 m（硬性门禁 0.5 ~ 5.0 m）。",
    ]
    for line in instructions:
        _add_left_line(doc, line, size_pt=9.5, space_after_pt=2)

    _add_left_line(doc, "二、标志点实测尺寸与基准角坐标登记表（统一测黑框左上角，自动换算中心）", size_pt=11.5, bold=True, color_rgb=(30, 64, 175), space_before_pt=6, space_after_pt=4)
    t1 = doc.add_table(rows=8, cols=6)
    t1.style = "Table Grid"
    headers1 = ["编号", "ArUco ID", "建议左上角 (Xw, 0, Zw) m", "钢尺实测 size_m (m)", "实测基准角 (X, 0, Z) m\n（左上角）", "朝向 yaw (deg)"]
    for j, h in enumerate(headers1):
        t1.rows[0].cells[j].text = h
    for i, m in enumerate(manifest["markers"], start=1):
        cx, cy, cz = m["recommended_center_world_m"]
        cx -= NOMINAL_SIZE_M / 2
        cz -= NOMINAL_SIZE_M / 2
        t1.rows[i].cells[0].text = m["number"]
        t1.rows[i].cells[1].text = f"ID {m['id']}"
        t1.rows[i].cells[2].text = f"({cx:.2f}, {cy:.2f}, {cz:.2f})"
        t1.rows[i].cells[3].text = "0.150（待复测）"
        t1.rows[i].cells[4].text = "(      , 0,      )"
        t1.rows[i].cells[5].text = "0°"
    t1.rows[7].cells[0].text = "#V1"
    t1.rows[7].cells[1].text = "独立验证点"
    t1.rows[7].cells[2].text = "视场中央非共线空位"
    t1.rows[7].cells[3].text = "不参与 PnP"
    t1.rows[7].cells[4].text = "(      , 0,      )"
    t1.rows[7].cells[5].text = "—"
    _style_table(t1, font_size_pt=9)

    _add_left_line(doc, "三、A / B / C 三机位外参标定与门禁 G2-b 验收表", size_pt=11.5, bold=True, color_rgb=(30, 64, 175), space_before_pt=8, space_after_pt=4)
    t2 = doc.add_table(rows=4, cols=7)
    t2.style = "Table Grid"
    headers2 = ["机位", "三脚架实高 (m)", "解算光心 Yw (m)\n[0.5~5.0]", "重投影误差 (px)\n[<= 2.0 px]", "#V1 重建坐标 (X, Z)", "#V1 误差 (cm)\n[< 5 cm]", "session_id / 达标"]
    for j, h in enumerate(headers2):
        t2.rows[0].cells[j].text = h
    for idx_pos, pos in enumerate(["机位 A", "机位 B", "机位 C"], start=1):
        t2.rows[idx_pos].cells[0].text = pos
        for j in range(1, 7):
            t2.rows[idx_pos].cells[j].text = ""
    _style_table(t2, font_size_pt=9)

    _add_left_line(
        doc,
        "四、现场运行命令：1) calibrate.py --mode extrinsic --input 0 --config_dir EE318_Tennis_Trajectory/config   "
        "2) verify_extrinsic_stage3.py --gt-xz <Xv> <Zv> --input 0 --position A",
        size_pt=8.8,
        bold=False,
        color_rgb=(55, 65, 81),
        space_before_pt=6,
        space_after_pt=0,
    )

    desktop_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(desktop_docx))
    backup_docx = out_dir / desktop_docx.name
    shutil.copy2(str(desktop_docx), str(backup_docx))
    print(f"[OK] Saved Word print pack to Desktop: {desktop_docx}")
    print(f"[OK] Saved backup copy in project:     {backup_docx}")


def main():
    parser = argparse.ArgumentParser(description="Generate Stage 3 ArUco markers and print-ready Word pack.")
    parser.add_argument("--mode", choices=["markers", "docx"], required=True, help="markers (needs cv2) or docx (needs python-docx)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Project directory for ArUco PNGs and manifest")
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT_PATH, help="Path to field_layout.json")
    parser.add_argument("--desktop-docx", type=Path, default=DEFAULT_DESKTOP_DOCX, help="Output Word path on Desktop")
    args = parser.parse_args()

    if args.mode == "markers":
        generate_markers(args.out_dir, args.layout)
    elif args.mode == "docx":
        generate_docx(args.out_dir, args.desktop_docx)


if __name__ == "__main__":
    main()
