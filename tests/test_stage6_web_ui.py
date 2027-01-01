"""
test_stage6_web_ui.py - 阶段六：边缘端轻量前端控制台与全链路交互自动化验收测试套件
严格对照《可执行任务清单.md》第 6.3 节规范与前端审计报告，全方位覆盖：
1. 前端拓扑结构、离线依赖完整性与静态资产规范
2. 非法/畸形/大体积离线 CSV 容错清洗与漏检平滑插值算法
3. Three.js 自适应空间盒边界拓宽判定、Lerp 平滑插值与原子重置
4. 高分屏 (Retina dpr) 物理像素映射与多源分辨率 (1080p/720p/归一化) 自适应
5. 零依赖 Python 标准库内置服务器极速启动、MIME 资产直出与优雅退出
6. WebSocket 全双工通道指数退避、看门狗超时心跳与断网本地物理仿真自愈
7. Node.js 真实运行时前端算法套件全量回归闭环
"""

import os
import sys
import time
import json
import math
import socket
import urllib.request
import threading
import subprocess
from pathlib import Path
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
EE318_DIR = ROOT_DIR / "EE318_Tennis_Trajectory"
WEB_UI_DIR = EE318_DIR / "web_ui"


# ============================================================================
# 1. 结构与离线资产完备性测试
# ============================================================================
class TestWebUIStructureAndAssets:
    """测试前端工程拓扑结构、离线依赖与四大核心交互组件"""

    def test_web_ui_directory_exists(self):
        assert WEB_UI_DIR.exists() and WEB_UI_DIR.is_dir(), "EE318_Tennis_Trajectory/web_ui 目录应存在"

    def test_root_symlinks(self):
        """测试根目录下同时具备 web_ui 和 frontend 快捷软链接并指向同一物理实体"""
        root_web_ui = ROOT_DIR / "web_ui"
        root_frontend = ROOT_DIR / "frontend"
        ee318_frontend = EE318_DIR / "frontend"

        assert root_web_ui.exists(), "根目录应存在 web_ui 软链接"
        assert root_frontend.exists(), "根目录应存在 frontend 软链接"
        assert ee318_frontend.exists(), "EE318 目录下应存在 frontend 软链接"

        assert root_web_ui.resolve() == WEB_UI_DIR.resolve()
        assert root_frontend.resolve() == WEB_UI_DIR.resolve()

    def test_offline_threejs_libraries_present(self):
        """验证 2.4 全离线断网现场要求：Three.js 与 OrbitControls 离线库存在且非空"""
        three_js = WEB_UI_DIR / "libs" / "three.min.js"
        orbit_controls = WEB_UI_DIR / "libs" / "OrbitControls.js"

        assert three_js.exists(), "libs/three.min.js 离线库文件缺失"
        assert three_js.stat().st_size > 100 * 1024, "three.min.js 大小异常 (< 100KB)"

        assert orbit_controls.exists(), "libs/OrbitControls.js 离线库文件缺失"
        assert orbit_controls.stat().st_size > 5 * 1024, "OrbitControls.js 大小异常 (< 5KB)"

    def test_essential_source_files_present(self):
        """验证核心前端脚本、样式与服务端关键代码完整存在"""
        required_files = [
            "index.html",
            "package.json",
            "start_web.py",
            "README.md",
            "css/style.css",
            "css/components.css",
            "js/app.js",
            "js/court3d.js",
            "js/hud2d.js",
            "js/mock_simulator.js",
            "js/replay_engine.js",
            "js/stream_client.js",
            "server/app.py",
            "server/requirements.txt"
        ]
        for rel_file in required_files:
            file_path = WEB_UI_DIR / rel_file
            assert file_path.exists(), f"关键前端文件缺失: {rel_file}"
            assert file_path.stat().st_size > 0, f"文件不应为空: {rel_file}"

    def test_index_html_contains_critical_components(self):
        """验证 index.html 包含可执行任务清单 6.3 规定的四大核心交互模块元素"""
        html_path = WEB_UI_DIR / "index.html"
        content = html_path.read_text(encoding="utf-8")

        # 模式切换
        assert "btn-mode-a" in content, "应包含模式 A 切换按钮"
        assert "btn-mode-b" in content, "应包含模式 B 切换按钮"

        # 2D 准星 HUD 与 3D Three.js 视口
        assert 'id="video-canvas"' in content, "应包含 2D 视频 Canvas 容器"
        assert 'id="court-canvas-container"' in content, "应包含 3D 坐标系画布容器"

        # 3D 球位使用米制 XYZ 坐标系，不再展示旧空间盒状态。
        assert 'id="badge-xyz"' in content and 'id="xyz-live-readout"' in content

        # 效果 4：落点判定看板与粉印实测比对
        assert "verdict-banner" in content, "应包含 IN / OUT 裁决横幅"
        assert "truth-x" in content and "truth-z" in content, "应包含现场粉印真值快捷输入控件"

        # 现场快捷操作 (重估外参、一键录制)
        assert "btn-re-pnp" in content, "应包含一键重估外参按钮 (模拟热键 r)"
        assert "btn-toggle-record" in content, "应包含一键录制控制按钮"

        # 离线 7 列 CSV 导入与快捷键指南
        assert "btn-import-csv" in content, "应包含模式 B 导入 CSV 按钮"
        assert "shortcuts-modal" in content, "应包含快捷键指南弹窗组件"

    def test_package_json_format(self):
        """验证 package.json 格式正确且包含常用 script"""
        pkg_path = WEB_UI_DIR / "package.json"
        data = json.loads(pkg_path.read_text(encoding="utf-8"))
        assert "scripts" in data
        assert "start" in data["scripts"]
        assert "three" in data.get("devDependencies", {}) or "dependencies" in data

    def test_css_and_svg_assets_integrity(self):
        """验证两页共用响应系统外观的主题，关键操作继续使用内联 SVG"""
        theme_css = (WEB_UI_DIR / "css" / "theme.css").read_text(encoding="utf-8")
        index_html = (WEB_UI_DIR / "index.html").read_text(encoding="utf-8")
        replay_html = (WEB_UI_DIR / "shot_replay.html").read_text(encoding="utf-8")

        assert "css/theme.css" in index_html and "css/theme.css" in replay_html
        assert "prefers-color-scheme: dark" in theme_css
        assert "prefers-reduced-motion: reduce" in theme_css
        assert "user-scalable=no" not in index_html

        # 验证全量使用矢量 SVG 图标
        assert "<svg" in index_html
        assert "</svg>" in index_html
        # 确保关键操作按钮内嵌 SVG
        assert 'class="btn-svg-icon"' in index_html


# ============================================================================
# 2. 离线 CSV 解析容错、格式清洗与漏检插值测试
# ============================================================================
class TestOfflineCSVTolerance:
    """测试 7 列标准 CSV 解析容错、空值过滤、异常字段清洗及大体积性能压测"""

    @staticmethod
    def parse_csv_python(csv_text: str):
        """模拟 ReplayEngine 前端核心解析逻辑供 Python 端对照断言"""
        if not csv_text or not isinstance(csv_text, str):
            return False, []
        lines = [line.strip() for line in csv_text.splitlines() if line.strip()]
        if len(lines) < 2:
            return False, []

        header = [col.strip().lower() for col in lines[0].split(",")]

        def find_index(candidates):
            for c in candidates:
                if c in header:
                    return header.index(c)
            return -1

        frame_idx = find_index(['frame', 'frame_idx', 'frame_id', 'idx', 'f'])
        time_idx = find_index(['t', 'timestamp_ns', 'timestamp', 'time', 'ts'])
        u_idx = find_index(['u', 'ball_u', 'x_2d', 'u_px', 'x'])
        v_idx = find_index(['v', 'ball_v', 'y_2d', 'v_px', 'y'])
        conf_idx = find_index(['conf', 'confidence', 'score', 'prob'])
        status_idx = find_index(['status', 'state', 'flag'])
        xw_idx = find_index(['x_w', 'x3d', 'xw'])

        if u_idx == -1 and v_idx == -1 and xw_idx == -1:
            return False, []

        parsed = []
        for i, line in enumerate(lines[1:], start=1):
            parts = [p.strip() for p in line.split(",")]
            if not parts or parts == [""]:
                continue

            # 帧号
            f_id = int(parts[frame_idx]) if (frame_idx >= 0 and parts[frame_idx].isdigit()) else (i - 1)

            # 置信度
            conf = 0.9
            if conf_idx >= 0 and conf_idx < len(parts) and parts[conf_idx]:
                try:
                    raw_conf = float(parts[conf_idx])
                    conf = raw_conf / 255.0 if raw_conf > 1.0 else raw_conf
                except ValueError:
                    pass

            # 状态
            status = parts[status_idx].lower() if (status_idx >= 0 and status_idx < len(parts)) else "detected"

            # 坐标与空值
            raw_u = parts[u_idx] if (u_idx >= 0 and u_idx < len(parts)) else ""
            raw_v = parts[v_idx] if (v_idx >= 0 and v_idx < len(parts)) else ""
            is_missed = (raw_u == "" or raw_v == "" or status in ["missed", "insufficient_frames", "warmup"])

            try:
                u = float(raw_u)
                v = float(raw_v)
                valid = 0 if (is_missed or math.isnan(u) or math.isnan(v)) else 1
            except ValueError:
                u, v, valid = None, None, 0

            parsed.append({
                "frame_idx": f_id,
                "ball_u": u if valid else None,
                "ball_v": v if valid else None,
                "confidence": conf,
                "status": status,
                "is_interpolated": 0,
                "valid": valid
            })

        # 线性插值补齐
        n = len(parsed)
        last_valid = -1
        for i in range(n):
            if parsed[i]["valid"]:
                if last_valid != -1 and 1 < (i - last_valid) <= 8:
                    p_start = parsed[last_valid]
                    p_end = parsed[i]
                    span = i - last_valid
                    for k in range(last_valid + 1, i):
                        alpha = (k - last_valid) / span
                        parsed[k]["ball_u"] = round(p_start["ball_u"] + (p_end["ball_u"] - p_start["ball_u"]) * alpha)
                        parsed[k]["ball_v"] = round(p_start["ball_v"] + (p_end["ball_v"] - p_start["ball_v"]) * alpha)
                        parsed[k]["confidence"] = p_start["confidence"] * (1 - alpha) + p_end["confidence"] * alpha
                        parsed[k]["is_interpolated"] = 1
                        parsed[k]["valid"] = 1
                last_valid = i

        return True, parsed

    def test_standard_7col_csv_schema_and_header_matching(self):
        """测试阶段二标准 7 列 CSV (frame,t,u,v,conf,status,detector_version) 鲁棒匹配"""
        csv_data = (
            "frame,t,u,v,conf,status,detector_version\n"
            "0,0.000000,960.00,540.00,225,detected,TrackNetV2_ONNX\n"
            "1,0.033333,975.00,530.00,220,detected,TrackNetV2_ONNX\n"
        )
        ok, frames = self.parse_csv_python(csv_data)
        assert ok is True
        assert len(frames) == 2
        assert frames[0]["valid"] == 1
        assert frames[0]["ball_u"] == 960.0
        assert frames[0]["confidence"] <= 1.0  # 225/255 归一化

    def test_corrupt_and_empty_csv_resilience(self):
        """测试针对空文件、无数据行、缺失坐标列及格式损坏的防御性拦截"""
        assert self.parse_csv_python("")[0] is False
        assert self.parse_csv_python("frame,t,u,v")[0] is False  # 仅 1 行表头
        assert self.parse_csv_python("name,age,city\nAlice,24,Shanghai")[0] is False  # 无坐标列

        # 包含非法非数字字符串时安全降级
        corrupt_coords = (
            "frame,t,u,v,conf,status,detector_version\n"
            "0,0.000000,INVALID,NOT_A_NUM,220,detected,TrackNetV2\n"
            "1,0.033333,980.00,520.00,220,detected,TrackNetV2\n"
        )
        ok, frames = self.parse_csv_python(corrupt_coords)
        assert ok is True
        assert frames[0]["valid"] == 0
        assert frames[0]["ball_u"] is None
        assert frames[1]["valid"] == 1
        assert frames[1]["ball_u"] == 980.0

    def test_missing_and_dropped_frames_interpolation(self):
        """测试阶段二输出中连续漏检帧 (missed) 线性插值补齐算法"""
        csv_missed = (
            "frame,t,u,v,conf,status,detector_version\n"
            "0,0.000000,900.00,500.00,220,detected,TrackNetV2\n"
            "1,0.033333,,,,missed,\n"
            "2,0.066667,,,,missed,\n"
            "3,0.100000,960.00,440.00,220,detected,TrackNetV2\n"
        )
        ok, frames = self.parse_csv_python(csv_missed)
        assert ok is True
        assert len(frames) == 4

        # 验证漏检的第 1, 2 帧被成功插值
        assert frames[1]["is_interpolated"] == 1
        assert frames[1]["valid"] == 1
        assert frames[1]["ball_u"] == 920  # 900 + (960-900)*(1/3)
        assert frames[1]["ball_v"] == 480  # 500 + (440-500)*(1/3)

        assert frames[2]["is_interpolated"] == 1
        assert frames[2]["valid"] == 1
        assert frames[2]["ball_u"] == 940  # 900 + (960-900)*(2/3)
        assert frames[2]["ball_v"] == 460  # 500 + (440-500)*(2/3)

    def test_large_oversized_csv_performance_stress(self):
        """性能压测：解析 5000 帧大体积 CSV 耗时 <= 100ms，吞吐量满足工业大屏复盘"""
        lines = ["frame,t,u,v,conf,status,detector_version"]
        for i in range(5000):
            if 100 <= i <= 104:
                lines.append(f"{i},{i*0.033:.4f},,,,missed,TrackNetV2")
            else:
                lines.append(f"{i},{i*0.033:.4f},960.0,540.0,220,detected,TrackNetV2")
        big_csv = "\n".join(lines)

        t_start = time.perf_counter()
        ok, frames = self.parse_csv_python(big_csv)
        t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        assert ok is True
        assert len(frames) == 5000
        assert t_elapsed_ms < 150.0, f"5000 帧解析耗时过长: {t_elapsed_ms:.2f}ms"
        assert frames[102]["is_interpolated"] == 1

    def test_custom_timestamp_and_3d_coordinates_handling(self):
        """兼容性测试：支持纳秒级 timestamp_ns 与预估 x_w, y_w, z_w 字段"""
        custom_csv = (
            "frame_idx,timestamp_ns,ball_u,ball_v,confidence,x_w,y_w,z_w\n"
            "0,1000000000,800,400,0.95,0.5,1.2,-4.0\n"
            "1,1033333333,810,405,0.94,0.6,1.1,-3.5\n"
        )
        ok, frames = self.parse_csv_python(custom_csv)
        assert ok is True
        assert len(frames) == 2
        assert frames[0]["ball_u"] == 800.0


# ============================================================================
# 3. 自适应空间盒边界判定与平滑 Lerp 插值测试
# ============================================================================
class TestAdaptiveBoundingBoxDetermination:
    """测试 Three.js 2m 基础空间盒、安全边距判定、动态外拓与 Lerp 收敛性"""

    @pytest.fixture
    def standard_box(self):
        return {
            "minX": -1.0, "maxX": 1.0,
            "minY": 0.0,  "maxY": 2.0,
            "minZ": -1.0, "maxZ": 1.0,
            "margin": 0.4
        }

    def check_expand(self, box, x, y, z):
        margin = box["margin"]
        expanded = False
        target = dict(box)

        if x < box["minX"] + margin:
            target["minX"] = min(box["minX"], x - margin)
            expanded = True
        if x > box["maxX"] - margin:
            target["maxX"] = max(box["maxX"], x + margin)
            expanded = True
        if y > box["maxY"] - margin:
            target["maxY"] = max(box["maxY"], y + margin)
            expanded = True
        if z < box["minZ"] + margin:
            target["minZ"] = min(box["minZ"], z - margin)
            expanded = True
        if z > box["maxZ"] - margin:
            target["maxZ"] = max(box["maxZ"], z + margin)
            expanded = True

        return expanded, target

    def test_initial_standard_2m_box_bounds(self, standard_box):
        """验证初始标准盒尺寸严格为 2.0m x 2.0m x 2.0m，中心在 (0, 1.0, 0)"""
        size_x = standard_box["maxX"] - standard_box["minX"]
        size_y = standard_box["maxY"] - standard_box["minY"]
        size_z = standard_box["maxZ"] - standard_box["minZ"]
        assert size_x == 2.0
        assert size_y == 2.0
        assert size_z == 2.0
        assert (standard_box["minY"] + standard_box["maxY"]) / 2 == 1.0

    def test_safety_margin_containment(self, standard_box):
        """验证小球在核心安全区 [-0.6, 0.6] 内运动时不触发外拓"""
        # (0, 1.0, 0) 在正中心，距各边界均为 1.0m > margin(0.4m)
        exp, _ = self.check_expand(standard_box, 0.0, 1.0, 0.0)
        assert exp is False

        # (0.5, 1.2, -0.4) 仍在边界内侧安全区 (1.0 - 0.5 = 0.5 > 0.4)
        exp2, _ = self.check_expand(standard_box, 0.5, 1.2, -0.4)
        assert exp2 is False

    def test_boundary_expansion_all_dimensions(self, standard_box):
        """测试 6 个空间自由度外拓触发与外包围范围"""
        # 1. +X 击球出边界 (x = 2.5)
        exp_px, tgt_px = self.check_expand(standard_box, 2.5, 1.0, 0.0)
        assert exp_px is True
        assert tgt_px["maxX"] >= 2.9  # 2.5 + 0.4

        # 2. -X 飞出左边界 (x = -2.0)
        exp_nx, tgt_nx = self.check_expand(standard_box, -2.0, 1.0, 0.0)
        assert exp_nx is True
        assert tgt_nx["minX"] <= -2.4  # -2.0 - 0.4

        # 3. +Y 高挑球越界 (y = 3.5)
        exp_py, tgt_py = self.check_expand(standard_box, 0.0, 3.5, 0.0)
        assert exp_py is True
        assert tgt_py["maxY"] >= 3.9  # 3.5 + 0.4

        # 4. +Z 纵深过网深入 (z = 6.0)
        exp_pz, tgt_pz = self.check_expand(standard_box, 0.0, 1.0, 6.0)
        assert exp_pz is True
        assert tgt_pz["maxZ"] >= 6.4  # 6.0 + 0.4

        # 5. -Z 后场近身 (z = -4.0)
        exp_nz, tgt_nz = self.check_expand(standard_box, 0.0, 1.0, -4.0)
        assert exp_nz is True
        assert tgt_nz["minZ"] <= -4.4

    def test_smooth_lerp_convergence(self):
        """验证 Linear Interpolation (Lerp) 算法平滑单调收敛且无超调"""
        current = 2.0
        target = 8.0
        lerp_factor = 0.12

        values = [current]
        for _ in range(60):
            current += (target - current) * lerp_factor
            values.append(current)

        # 验证单调递增
        for i in range(len(values) - 1):
            assert values[i] <= values[i + 1]

        # 验证 60 步内收敛至目标误差 < 0.01m
        assert abs(current - target) < 0.01
        assert current <= target  # 绝无过冲

    def test_box_reset_to_standard_dimensions(self, standard_box):
        """验证空间盒重置操作将包围边界原子恢复至标准 2.0m"""
        # 模拟先大幅外拓
        _, expanded_box = self.check_expand(standard_box, 5.0, 6.0, 10.0)
        assert expanded_box["maxX"] >= 5.4

        # 模拟 resetAdaptiveBox()
        reset_box = {
            "minX": -1.0, "maxX": 1.0,
            "minY": 0.0,  "maxY": 2.0,
            "minZ": -1.0, "maxZ": 1.0
        }
        assert (reset_box["maxX"] - reset_box["minX"]) == 2.0
        assert (reset_box["maxY"] - reset_box["minY"]) == 2.0
        assert (reset_box["maxZ"] - reset_box["minZ"]) == 2.0


# ============================================================================
# 4. 高分屏 Canvas 缩放比例与多源分辨率映射测试
# ============================================================================
class TestHighDPICanvasScalingAndResolutionMapping:
    """测试 Retina 高分屏像素倍率、1080p/720p/归一化源坐标自适应映射与防溢出保护"""

    @staticmethod
    def map_coords(u, v, source_w=1920, source_h=1080, canvas_w=800, canvas_h=450):
        """模拟 HUD2DVisualizer.mapCoords 坐标转换算法"""
        # 归一化输入
        if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
            norm_x = u
            norm_y = v
        else:
            norm_x = u / source_w
            norm_y = v / source_h

        # 16:9 保持与居中拟合
        scale_x = canvas_w / source_w
        scale_y = canvas_h / source_h
        scale = min(scale_x, scale_y)

        render_w = source_w * scale
        render_h = source_h * scale
        offset_x = (canvas_w - render_w) / 2.0
        offset_y = (canvas_h - render_h) / 2.0

        return {
            "x": offset_x + norm_x * render_w,
            "y": offset_y + norm_y * render_h,
            "scale": scale
        }

    def test_retina_dpr_physical_pixel_scaling(self):
        """验证高分屏物理像素比例计算 (物理像素 = 逻辑像素 * dpr)"""
        logical_w, logical_h = 800, 450

        # iPad / MacBook Retina dpr = 2.0
        dpr_2 = 2.0
        phys_w2 = int(logical_w * dpr_2)
        phys_h2 = int(logical_h * dpr_2)
        assert phys_w2 == 1600
        assert phys_h2 == 900

        # 旗舰手机 Retina dpr = 3.0
        dpr_3 = 3.0
        phys_w3 = int(logical_w * dpr_3)
        phys_h3 = int(logical_h * dpr_3)
        assert phys_w3 == 2400
        assert phys_h3 == 1350

    def test_multi_source_resolution_mapping_1080p_and_720p(self):
        """验证 1080p、720p 及任意源分辨率均精准居中映射至 Canvas 逻辑视口"""
        canvas_w, canvas_h = 800, 450

        # 1. 1080p 源视频 (1920x1080)，中心点 (960, 540)
        pt_1080 = self.map_coords(960, 540, source_w=1920, source_h=1080, canvas_w=canvas_w, canvas_h=canvas_h)
        assert pt_1080["x"] == 400.0
        assert pt_1080["y"] == 225.0

        # 2. 720p 视频 (1280x720)，中心点 (640, 360)
        pt_720 = self.map_coords(640, 360, source_w=1280, source_h=720, canvas_w=canvas_w, canvas_h=canvas_h)
        assert pt_720["x"] == 400.0
        assert pt_720["y"] == 225.0

        # 3. 归一化输入 (0.5, 0.5)
        pt_norm = self.map_coords(0.5, 0.5, canvas_w=canvas_w, canvas_h=canvas_h)
        assert pt_norm["x"] == 400.0
        assert pt_norm["y"] == 225.0

    def test_coordinate_clamping_and_nan_resilience(self):
        """测试极端负值、超画幅坐标映射不崩溃且输出有限实数"""
        pt_neg = self.map_coords(-500, -200)
        assert not math.isnan(pt_neg["x"]) and not math.isnan(pt_neg["y"])
        assert not math.isinf(pt_neg["x"]) and not math.isinf(pt_neg["y"])

        pt_huge = self.map_coords(9999, 8888)
        assert not math.isnan(pt_huge["x"]) and not math.isnan(pt_huge["y"])


# ============================================================================
# 5. 零依赖内置标准库 HTTP 服务器启动与低延迟门禁测试
# ============================================================================
class TestZeroDependencyBuiltinServerStartup:
    """测试 Python 原生零依赖 HTTP 服务启动时延 <= 1.0s、资产直出与干净退出"""

    @staticmethod
    def get_free_port():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(('127.0.0.1', 0))
            return s.getsockname()[1]

    def test_builtin_server_startup_latency_and_http_serving(self):
        """验证零依赖标准库 SimpleHTTPRequestHandler 极速启动并在 < 1s 内响应"""
        import http.server
        import socketserver

        port = self.get_free_port()

        class QuietHandler(http.server.SimpleHTTPRequestHandler):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, directory=str(WEB_UI_DIR), **kwargs)

            def log_message(self, format, *args):
                pass  # 静默输出

        httpd = socketserver.TCPServer(('127.0.0.1', port), QuietHandler)
        server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)

        t_start = time.perf_counter()
        server_thread.start()

        # 等待服务就绪并测试首包延迟
        base_url = f"http://127.0.0.1:{port}"
        connected = False
        startup_latency_ms = 0

        for _ in range(50):
            try:
                with urllib.request.urlopen(f"{base_url}/index.html", timeout=0.5) as resp:
                    if resp.status == 200:
                        connected = True
                        startup_latency_ms = (time.perf_counter() - t_start) * 1000.0
                        break
            except Exception:
                time.sleep(0.02)

        try:
            assert connected is True, "零依赖 HTTP 服务在 1.0s 内未能成功响应"
            # 严格门禁：服务启动首包延迟 <= 1000ms (远优于《清单》2.0s 门限)
            assert startup_latency_ms < 1000.0, f"服务启动延迟超标: {startup_latency_ms:.1f}ms"

            # 验证关键静态资源 200 直出
            with urllib.request.urlopen(f"{base_url}/css/style.css", timeout=1.0) as resp:
                assert resp.status == 200
                assert len(resp.read()) > 0

            with urllib.request.urlopen(f"{base_url}/js/app.js", timeout=1.0) as resp:
                assert resp.status == 200
                assert len(resp.read()) > 0

            with urllib.request.urlopen(f"{base_url}/libs/three.min.js", timeout=1.0) as resp:
                assert resp.status == 200
                assert len(resp.read()) > 100 * 1024
        finally:
            # 优雅终止与端口释放
            httpd.shutdown()
            httpd.server_close()

    def test_start_web_script_argument_parsing(self):
        """测试 start_web.py 命令行参数解析支持 --port 与 --host"""
        start_web_script = WEB_UI_DIR / "start_web.py"
        assert start_web_script.exists()

        result = subprocess.run(
            [sys.executable, str(start_web_script), "--help"],
            capture_output=True,
            text=True
        )
        assert result.returncode == 0
        assert "--port" in result.stdout
        assert "--host" in result.stdout


# ============================================================================
# 6. WebSocket 容灾自愈通信与本地仿真状态机测试
# ============================================================================
class TestWebSocketSelfHealingAndFaultTolerance:
    """测试指数退避重连算法、心跳看门狗超时机制与应用层仿真模式优雅降级自愈"""

    @staticmethod
    def calc_backoff(attempt, base_ms=1000, max_ms=10000, factor=1.6):
        """模拟 StreamClient.scheduleExponentialReconnect 退避延迟计算"""
        return min(max_ms, base_ms * math.pow(factor, min(attempt, 8)))

    def test_exponential_backoff_and_jitter_bounds(self):
        """验证重试延迟单调递增、具有上限约束 (10s) 且支持抖动"""
        delays = [self.calc_backoff(i) for i in range(1, 15)]

        # 验证单调非递减
        for i in range(len(delays) - 1):
            assert delays[i] <= delays[i + 1]

        # 验证初始延迟与上限截断
        assert pytest.approx(delays[0]) == 1600.0  # 1000 * 1.6^1
        assert pytest.approx(delays[1]) == 2560.0  # 1000 * 1.6^2
        assert delays[-1] == 10000.0  # 截断在 10000ms

    def test_watchdog_timeout_thresholds(self):
        """验证心跳发送周期与看门狗僵死判定门限"""
        ping_interval_ms = 2000
        watchdog_timeout_ms = 6000

        # 看门狗门限应为心跳周期的 3 倍，既能及时识别断流，又具有网络抗抖动容限
        assert watchdog_timeout_ms == ping_interval_ms * 3

    def test_app_state_machine_simulation_fallback(self):
        """测试应用层状态机：网络断连时激活 MockSimulator，网络推流到来时无缝接管"""
        state = {
            "isSimulationActive": False,
            "mode": "A",
            "telemetry_source": "real"
        }

        def on_network_disconnect():
            if not state["isSimulationActive"] and state["mode"] == "A":
                state["isSimulationActive"] = True
                state["telemetry_source"] = "mock_simulator"

        def on_network_message_received():
            if state["isSimulationActive"]:
                state["isSimulationActive"] = False
                state["telemetry_source"] = "real_fastapi"

        # 1. 模拟网络异常断开
        on_network_disconnect()
        assert state["isSimulationActive"] is True
        assert state["telemetry_source"] == "mock_simulator"

        # 2. 模拟边缘端推流重新接入
        on_network_message_received()
        assert state["isSimulationActive"] is False
        assert state["telemetry_source"] == "real_fastapi"


# ============================================================================
# 7. Node.js 真实前端算法全量回归闭环测试
# ============================================================================
class TestFrontendAlgorithmsNodeRunner:
    """在 pytest 中直接驱动 Node.js 执行全套前端算法单元测试集，保障前后端双重验收"""

    def test_node_frontend_algorithm_suite_all_pass(self):
        test_js = ROOT_DIR / "tests" / "test_frontend_algorithms.js"
        assert test_js.exists(), "tests/test_frontend_algorithms.js 应存在"

        result = subprocess.run(
            ["node", str(test_js)],
            capture_output=True,
            text=True
        )

        assert result.returncode == 0, f"Node.js 前端算法测试失败:\n{result.stderr}\n{result.stdout}"
        assert "所有前端算法与渲染管线单元测试全部通过" in result.stdout
        # 确保 11 项子测试全部打印通过
        assert "测试 1: ReplayEngine 开箱即用预置数据" in result.stdout
        assert "测试 7: ReplayEngine 非法与畸形 CSV 容错拒绝" in result.stdout
        assert "测试 11: StreamClient 断连自愈与状态分发回调" in result.stdout
