"""
CameraCapture 60秒连续取流与时间戳稳定性基准测试脚本
验证准则：
  1. 连续取流 60 秒（1800 帧 @ 30 fps）；
  2. 纳秒时间戳严格单调递增，无负向跳变；
  3. 异常时间跳变 (> 3倍期望帧间隔 = 100ms) 为 0；
  4. 丢帧率严格 < 1% (目标 0%)。
"""
import sys
import time
import cv2
import numpy as np
from pathlib import Path

# Add project root to path
script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.capture import CameraCapture


def run_60s_benchmark():
    print("=" * 70)
    print("开始 CameraCapture 60 秒连续取流稳定性基准测试")
    print("=" * 70)

    # 1. 自动生成 1800 帧测试视频 (60s @ 30fps)
    temp_video = project_root / "data" / "temp_60s_benchmark.mp4"
    temp_video.parent.mkdir(parents=True, exist_ok=True)
    
    print("生成 1800 帧合成测试视频流 (30 fps)...")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(temp_video), fourcc, 30.0, (320, 240))
    for i in range(1800):
        frame = np.full((240, 320, 3), (i % 256), dtype=np.uint8)
        cv2.putText(frame, f"Frame {i:04d}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    print("测试视频流生成完毕。")

    # 2. 启动 CameraCapture
    cap = CameraCapture(source=str(temp_video), buffer_size=5, drop_on_overflow=False)
    assert cap.start() is True
    print("CameraCapture 线程已启动，进入 60 秒实时取流监测...")

    timestamps_ns = []
    start_wall = time.time()
    target_interval = 1.0 / 30.0  # 33.33ms

    frame_count = 0
    t0 = time.time()

    try:
        while True:
            loop_t0 = time.time()
            ret, frame, ts_ns = cap.read_frame(timeout=1.0)
            if not ret or frame is None:
                break
            timestamps_ns.append(ts_ns)
            frame_count += 1

            if frame_count % 300 == 0:
                elapsed = time.time() - t0
                print(f"  已取流 {frame_count:4d}/1800 帧 | 运行时间: {elapsed:5.1f}s | 当前帧率: {frame_count/elapsed:4.1f} fps")

            # 模拟实时时钟步进 (30 fps)
            loop_elapsed = time.time() - loop_t0
            sleep_time = target_interval - loop_elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    finally:
        cap.stop()
        if temp_video.exists():
            temp_video.unlink()

    total_wall_time = time.time() - start_wall
    print("\n" + "=" * 70)
    print("60 秒基准测试数据统计与分析报告")
    print("=" * 70)

    assert frame_count == 1800, f"Expected 1800 frames, got {frame_count}"
    timestamps_arr = np.array(timestamps_ns, dtype=np.int64)
    deltas_ms = np.diff(timestamps_arr) / 1e6

    is_monotonic = bool(np.all(deltas_ms > 0))
    mean_delta = float(np.mean(deltas_ms))
    std_delta = float(np.std(deltas_ms))
    min_delta = float(np.min(deltas_ms))
    max_delta = float(np.max(deltas_ms))
    abnormal_jumps = int(np.sum(deltas_ms > 100.0))
    dropped_frames = cap.dropped_frames
    drop_rate = cap.drop_rate

    print(f"总运行墙钟时间: {total_wall_time:.2f} s")
    print(f"总成功捕获帧数: {frame_count} 帧")
    print(f"时间戳严格单调: {is_monotonic}")
    print(f"平均帧间隔    : {mean_delta:.3f} ms (标称: 33.333 ms)")
    print(f"间隔标准差(抖动): {std_delta:.3f} ms")
    print(f"最小帧间隔    : {min_delta:.3f} ms")
    print(f"最大帧间隔    : {max_delta:.3f} ms")
    print(f"异常跳变数(>100ms): {abnormal_jumps} 次")
    print(f"统计丢帧数    : {dropped_frames} 帧")
    print(f"实际丢帧率    : {drop_rate * 100:.2f}% (目标: < 1.0%)")

    assert is_monotonic, "时间戳存在倒流或非严格单调递增"
    assert abnormal_jumps == 0, f"检测到 {abnormal_jumps} 次异常时间跳变 (>100ms)"
    assert drop_rate < 0.01, f"丢帧率 {drop_rate*100:.2f}% 超过 1.0% 阈值"

    print("\n>>> 60秒连续取流与时间戳稳定性测试 100% 验收达标！ <<<")
    return {
        "total_wall_time": total_wall_time,
        "frame_count": frame_count,
        "is_monotonic": is_monotonic,
        "mean_delta_ms": mean_delta,
        "std_delta_ms": std_delta,
        "abnormal_jumps": abnormal_jumps,
        "dropped_frames": dropped_frames,
        "drop_rate": drop_rate
    }


if __name__ == "__main__":
    run_60s_benchmark()
