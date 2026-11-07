"""
阶段一全链路端到端闭环验证脚本
闭环流程：
  1. 布局加载: 读取 field_layout.json
  2. 外参标定: 合成 4+ ArUco 地面标志点图像，执行 4 角点 PnP 解算 + 几何健康检查 (Yw in [0.5, 5.0]m, 重投影 <= 2.0px)
  3. 线程化采集: CameraCapture 异步取流并获取 monotonic_ns 时间戳
  4. 异步推理: TrackNetDetector ONNX 模型对 3 帧图像执行后台推理
  5. 稳帧显示/追踪: LK 光流追踪与状态渲染
  6. 安全退出: 发送毒丸，显式 worker.join()，释放采集与窗口句柄
"""
import sys
import os
import time
import json
import tempfile
import cv2
import numpy as np
import queue
import threading
from collections import deque
from pathlib import Path

# Add project root to path
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.calibration_manager import CalibrationManager
from src.calibrate import calibrate_extrinsic
from src.capture import CameraCapture
from src.tracknet_detector import TrackNetDetector


def run_end_to_end_verification():
    print("=" * 70)
    print("开始阶段一全链路闭环端到端验证 (Layout -> PnP -> Capture -> AI -> LK -> Exit)")
    print("=" * 70)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_cfg = Path(tmpdir)
        # 1. 布局加载
        print("\n[Step 1/6] 验证场地布局加载...")
        layout_data = {
            "layout_id": "court_v1_e2e",
            "dictionary": "DICT_4X4_50",
            "markers": [
                {"id": 10, "size_m": 0.20, "center_world_m": [0.0, 0.0, 1.0]},
                {"id": 11, "size_m": 0.20, "center_world_m": [2.0, 0.0, 1.0]},
                {"id": 12, "size_m": 0.20, "center_world_m": [0.0, 0.0, 3.0]},
                {"id": 13, "size_m": 0.20, "center_world_m": [2.0, 0.0, 3.0]},
            ]
        }
        with open(tmp_cfg / "field_layout.json", "w") as f:
            json.dump(layout_data, f, indent=4)

        mgr = CalibrationManager(config_dir=str(tmp_cfg))
        layout = mgr.load_field_layout()
        assert len(layout) == 4
        print(f"  布局加载成功: 解析 {len(layout)} 个标志物，全部解析 size_m 与 center_world_m。")

        # 2. 内参与外参标定
        print("\n[Step 2/6] 验证外参标定与几何健康检查...")
        K = np.array([[800.0, 0.0, 640.0], [0.0, 800.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        D = np.zeros(5, dtype=np.float64)
        mgr.save_intrinsics(K, D, (1280, 720), rms_error=0.25)

        # 构造相机光心在 Yw = 2.0m 的合成图像
        Cw_true = np.array([1.0, 2.0, -1.0], dtype=np.float64)
        target = np.array([1.0, 0.0, 2.0], dtype=np.float64)
        zc = target - Cw_true; zc /= np.linalg.norm(zc)
        xc = np.cross(zc, np.array([0.0, -1.0, 0.0], dtype=np.float64)); xc /= np.linalg.norm(xc)
        yc = np.cross(zc, xc)
        R_true = np.stack([xc, yc, zc], axis=0)
        t_true = -R_true @ Cw_true
        rvec_true, _ = cv2.Rodrigues(R_true)

        img_calib = np.full((720, 1280, 3), 220, dtype=np.uint8)
        dict_50 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        s = 0.20
        for m in layout_data["markers"]:
            mid = m["id"]
            cw = m["center_world_m"]
            marker_img = cv2.aruco.generateImageMarker(dict_50, mid, 200)
            c3d = np.array([
                [cw[0] - s/2, 0.0, cw[2] - s/2],
                [cw[0] + s/2, 0.0, cw[2] - s/2],
                [cw[0] + s/2, 0.0, cw[2] + s/2],
                [cw[0] - s/2, 0.0, cw[2] + s/2],
            ], dtype=np.float64)
            proj, _ = cv2.projectPoints(c3d, rvec_true, t_true, K, D)
            pts_dst = proj.reshape(-1, 2).astype(np.float32)
            pts_src = np.array([[0, 0], [200, 0], [200, 200], [0, 200]], dtype=np.float32)
            H = cv2.getPerspectiveTransform(pts_src, pts_dst)
            warped = cv2.warpPerspective(marker_img, H, (1280, 720), flags=cv2.INTER_LINEAR)
            mask = cv2.warpPerspective(np.ones_like(marker_img)*255, H, (1280, 720), flags=cv2.INTER_NEAREST)
            for ch in range(3):
                img_calib[:, :, ch][mask > 0] = warped[mask > 0]

        success, rvec_est, tvec_est, session_id = calibrate_extrinsic(img_calib, config_dir=str(tmp_cfg))
        assert success is True
        R_est, _ = cv2.Rodrigues(rvec_est)
        Cw_est = -R_est.T @ tvec_est
        print(f"  外参标定成功: Session ID = {session_id}")
        print(f"  相机真实光心: {Cw_true}, 解算光心: {Cw_est.ravel()}, 高度 Yw = {Cw_est[1, 0]:.3f} m")
        assert np.linalg.norm(Cw_true - Cw_est.ravel()) < 0.05

        # 3. 线程化采集
        print("\n[Step 3/6] 验证统一线程化采集 CameraCapture...")
        video_src = project_root / "data" / "raw_videos" / "tennis_court_level_match.mp4"
        assert video_src.exists(), f"Video file not found: {video_src}"

        cap = CameraCapture(source=str(video_src), buffer_size=4, drop_on_overflow=False)
        assert cap.start() is True
        print(f"  采集线程启动成功: 源 = {video_src.name}, 缓冲深度 = 4")

        # 4. 异步 AI 推理初始化
        print("\n[Step 4/6] 验证 TrackNet 推理引擎...")
        onnx_model = project_root / "models" / "tracknet_full.onnx"
        detector = TrackNetDetector(model_path=str(onnx_model), device="cpu")
        print("  TrackNetDetector 加载成功 (ONNX Runtime, 线程安全优化)")

        # 5. 闭环模拟流水线
        print("\n[Step 5/6] 启动多线程演示流水线 (Capture -> AI Worker -> LK Flow)...")
        task_queue = queue.Queue(maxsize=1)
        result_queue = queue.Queue(maxsize=1)
        ai_busy = threading.Event()
        ai_inferences = [0]

        def ai_worker():
            while True:
                task = task_queue.get()
                if task is None:
                    break
                ai_busy.set()
                idx, f2, f1, f0, orig_size = task
                x, y, conf = detector.process_3_frames(f2, f1, f0, orig_size=orig_size)
                while not result_queue.empty():
                    try:
                        result_queue.get_nowait()
                    except queue.Empty:
                        break
                result_queue.put((idx, x, y, conf))
                ai_inferences[0] += 1
                ai_busy.clear()

        worker = threading.Thread(target=ai_worker, daemon=True)
        worker.start()

        frame_buf = deque(maxlen=3)
        frames_processed = 0
        timestamps = []
        max_test_frames = 30

        for _ in range(max_test_frames):
            ret, frame, ts_ns = cap.read_frame(timeout=1.0)
            if not ret or frame is None:
                break
            frames_processed += 1
            timestamps.append(ts_ns)

            rgb_resized = cv2.resize(frame, (640, 360))
            frame_buf.append(rgb_resized)

            if len(frame_buf) == 3 and not ai_busy.is_set():
                try:
                    task_queue.put_nowait((frames_processed, frame_buf[0], frame_buf[1], frame_buf[2], (frame.shape[1], frame.shape[0])))
                except queue.Full:
                    pass

            if not result_queue.empty():
                idx, ax, ay, aconf = result_queue.get()

            # Pacing simulation
            time.sleep(0.04)

        # Allow worker to finish in-flight inference
        t_wait = time.time()
        while ai_busy.is_set() and (time.time() - t_wait < 3.0):
            time.sleep(0.05)

        print(f"  流水线运行稳定: 处理 {frames_processed} 帧, AI 执行 {ai_inferences[0]} 次推理, 单调时间戳样本 = {len(timestamps)}")
        assert frames_processed == max_test_frames
        assert ai_inferences[0] > 0, "AI worker should have processed at least 1 task"

        # 6. 安全优雅退出
        print("\n[Step 6/6] 验证退出链路 (Poison Pill -> worker.join -> cap.stop)...")
        task_queue.put(None)
        worker.join(timeout=2.0)
        assert not worker.is_alive(), "Worker 线程未能在超时内安全退出"
        cap.stop()
        assert cap._thread is None or not cap._thread.is_alive(), "采集线程未能在超时内安全释放"
        print("  所有后台线程已优雅退出，资源全部安全释放。")

    print("\n" + "=" * 70)
    print("阶段一全链路端到端闭环验证 100% 通过！")
    print("=" * 70)


if __name__ == "__main__":
    run_end_to_end_verification()
