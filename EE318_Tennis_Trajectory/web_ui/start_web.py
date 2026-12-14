#!/usr/bin/env python3
"""
快速启动 EE318 前端控制台服务
自适应判断：
- 若安装了 fastapi 和 uvicorn，则启动全双工 WebSocket FastAPI 异步后端；
- 若未安装第三方依赖，则自动启动 Python 原生零依赖 HTTP 静态服务（零延迟直出）。
"""

import sys
import os
from pathlib import Path

# 路径定位与兼容性导入
WEB_UI_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEB_UI_DIR.parent

# 兼容各种工作目录启动 (项目根目录、web_ui 目录或作为外部模块调用)
for path_entry in [str(WEB_UI_DIR), str(WEB_UI_DIR.parent), str(PROJECT_ROOT.parent)]:
    if path_entry not in sys.path:
        sys.path.insert(0, path_entry)

try:
    from server.app import run_standalone
except ImportError:
    try:
        from web_ui.server.app import run_standalone
    except ImportError:
        from EE318_Tennis_Trajectory.web_ui.server.app import run_standalone

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="EE318 前端交互大屏启动脚本")
    parser.add_argument("--port", type=int, default=8000, help="服务端口 (默认 8000)")
    parser.add_argument("--host", default="0.0.0.0", help="监听 IP (默认 0.0.0.0 支持局域网平板访问)")
    args = parser.parse_args()

    run_standalone(host=args.host, port=args.port)
