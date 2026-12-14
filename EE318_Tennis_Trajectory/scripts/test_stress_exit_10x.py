"""
run_demo.py 并发压力与安全退出 10 轮连续稳定性测试脚本
验证准则：
  1. 模拟真实视频推理场景（后台 AI 推理并发工作）；
  2. 连续执行 10 次退出测试；
  3. 每次退出绝不发生 SIGSEGV、内存破坏或线程死锁；
  4. 进程返回码严格为 0。
"""
import sys
import os
import time
import subprocess
from pathlib import Path

script_dir = Path(__file__).resolve().parent
project_root = script_dir.parent


def run_10x_exit_stress():
    print("=" * 70)
    print("开始 run_demo.py 并发压力与退出稳定性 10 轮连续自动化测试")
    print("=" * 70)

    video_path = project_root / "data" / "raw_videos" / "tennis_court_level_match.mp4"
    assert video_path.exists(), f"Video file not found: {video_path}"

    python_bin = sys.executable
    demo_script = project_root / "run_demo.py"

    results = []

    for i in range(1, 11):
        t0 = time.time()
        # 启动主程序，运行 12 帧后模拟按 q 安全退出
        cmd = [
            python_bin, str(demo_script),
            "--video", str(video_path),
            "--max-frames", "12",
            "--headless"
        ]
        
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15.0
        )
        elapsed = time.time() - t0

        code = proc.returncode
        stdout = proc.stdout
        stderr = proc.stderr

        # 检查是否发生 SIGSEGV (code == -11 or code == 139) 或死锁超时
        is_clean = (code == 0) and ("Demo shutdown completed cleanly." in stdout)
        assert is_clean, f"Cycle {i} failed! Code: {code}, Stderr: {stderr}"

        results.append({
            "cycle": i,
            "returncode": code,
            "elapsed_s": elapsed,
            "clean_exit": is_clean
        })

        print(f"  [Cycle {i:2d}/10] 状态: PASSED | 返回码: {code} | 耗时: {elapsed:.2f}s | 输出: 正常捕获退出完成哨兵")

    print("\n" + "=" * 70)
    print("10 轮并发压力与退出稳定性测试全部顺利通过！无任何死锁或 SIGSEGV！")
    print("=" * 70)
    return results


if __name__ == "__main__":
    run_10x_exit_stress()
