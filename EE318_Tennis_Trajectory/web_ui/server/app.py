"""
EE318 边缘端轻量 FastAPI 异步后端与流式数据通道服务
技术路线：FastAPI + WebSocket 全双工通道 + 静态资源直出
解耦原则：与 TrackNet 推理引擎通过线程安全 TelemetryRingBuffer 解耦，CPU 额外负载 <= 5%
核心特性：
1. 线程安全信箱 (TelemetryRingBuffer)：容量 120 帧，算法主进程非阻塞写入；
2. 30 FPS WebSocket 主动推流协程，防止前端推流中断画面冻结；
3. /api/telemetry/push 与 /api/telemetry/history 外部推流及回溯端点；
4. 真实相机 MJPEG 与同帧预览端点；
5. uvicorn 实例直接绑定，彻底杜绝路径导入闪退。
"""

import os
import sys
import json
import time
import asyncio
import threading
from collections import deque
from pathlib import Path
from typing import Set, Dict, Any, List, Optional
from contextlib import asynccontextmanager

try:
    from fastapi import Body, FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Response
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
    from fastapi.middleware.cors import CORSMiddleware
    import uvicorn
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False


# 路径定位
BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR
PROJECT_ROOT = BASE_DIR.parent


class TelemetryRingBuffer:
    """
    线程安全轻量环形遥测信箱 (容量 120 帧，约 2~4 秒历史缓存)
    严格隔离算法主进程与网络广播线程，杜绝锁竞争与拖帧
    """
    def __init__(self, capacity: int = 120):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.lock = threading.Lock()
        self.seq_counter = 0

    def push(self, telemetry: Dict[str, Any]) -> int:
        with self.lock:
            self.seq_counter += 1
            item = dict(telemetry)
            item["seq"] = self.seq_counter
            item["received_at"] = time.time()
            self.buffer.append(item)
            return self.seq_counter

    def get_latest(self) -> Optional[Dict[str, Any]]:
        with self.lock:
            if not self.buffer:
                return None
            return dict(self.buffer[-1])

    def get_history(self, count: int = 30) -> List[Dict[str, Any]]:
        with self.lock:
            if not self.buffer:
                return []
            items = list(self.buffer)
            return items[-count:] if count < len(items) else items

    def clear(self):
        with self.lock:
            self.buffer.clear()


# 全局信箱实例
ring_buffer = TelemetryRingBuffer(capacity=120)
camera_session: Optional["LiveSession"] = None
review_manager: Optional["ReviewJobManager"] = None
event_loop: Optional[asyncio.AbstractEventLoop] = None

# 活跃 WebSocket 连接池
active_websockets: Set[Any] = set()


async def broadcast_message(msg: dict):
    """线程安全广播 JSON 消息至所有已连接网页客户端"""
    if not active_websockets:
        return
    payload = json.dumps(msg)
    for ws in list(active_websockets):
        try:
            await ws.send_text(payload)
        except Exception:
            active_websockets.discard(ws)


async def telemetry_broadcast_worker():
    """
    30 FPS 周期性推流协程，防止界面冻结并保持心跳保活
    若存在外部写入的最新遥测帧则实时透传，否则不发送遥测。
    """
    last_seq = 0
    while True:
        try:
            await asyncio.sleep(0.033)  # ~30 FPS 刷新率
            if not active_websockets:
                continue

            latest = ring_buffer.get_latest()
            now = time.time()

            # 若 500ms 内有外部算法主链推流
            if latest and latest.get("seq", 0) > last_seq and (now - latest.get("received_at", 0) < 0.6):
                last_seq = latest.get("seq", last_seq)
                payload = {
                    "type": "telemetry",
                    **latest
                }
                await broadcast_message(payload)
            # An empty mailbox means no real analysis data is available. Stay quiet
            # rather than generating telemetry that could be mistaken for a camera.
        except asyncio.CancelledError:
            break
        except Exception:
            await asyncio.sleep(0.1)


if FASTAPI_AVAILABLE:
    @asynccontextmanager
    async def lifespan(app_instance: Any):
        """生命周期管理：启动推流协程与离线复核队列，服务终止时优雅退出"""
        if __package__:
            from .live_session import LiveSession
            from .offline_review import ReviewJobManager
        else:
            from live_session import LiveSession
            from offline_review import ReviewJobManager
        global event_loop, camera_session, review_manager
        event_loop = asyncio.get_running_loop()
        recordings_root = BASE_DIR / "recordings"
        review_manager = ReviewJobManager(
            recordings_root=recordings_root,
            repo_root=PROJECT_ROOT.parent,
        )
        camera_session = LiveSession(
            output_root=recordings_root,
            config_dir=PROJECT_ROOT / "config",
            device=int(os.environ.get("EE318_CAMERA_DEVICE", "0")),
            publish=publish_camera_telemetry,
            review_manager=review_manager,
            repo_root=PROJECT_ROOT.parent,
        )
        stream_task = asyncio.create_task(telemetry_broadcast_worker())
        try:
            yield
        finally:
            try:
                await asyncio.to_thread(camera_session.stop)
            finally:
                camera_session = None
                try:
                    await asyncio.to_thread(review_manager.shutdown)
                finally:
                    review_manager = None
                    stream_task.cancel()
                    try:
                        await stream_task
                    except asyncio.CancelledError:
                        pass

    def publish_camera_telemetry(item: dict):
        ring_buffer.push(item)
    app = FastAPI(
        title="EE318 Tennis Trajectory Web Console",
        description="单目网球 3D 轨迹重构与落点预测边缘端实时控制台",
        version="1.1.0",
        lifespan=lifespan
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def disable_static_ui_cache(request, call_next):
        response = await call_next(request)
        path = request.url.path.lower()
        if path == "/" or path.endswith((".html", ".css", ".js")):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/status")
    async def get_status():
        """获取系统健康与实时遥测快照"""
        latest = ring_buffer.get_latest() or {}
        return JSONResponse({
            "status": "online",
            "active_clients": len(active_websockets),
            "ring_buffer_size": len(ring_buffer.buffer),
            "telemetry": latest
        })

    @app.get("/api/live/status")
    async def get_live_status():
        return JSONResponse(await asyncio.to_thread(camera_session.status) if camera_session else
                            {"running": False, "recording": False, "error": "Camera service is not initialized"})

    @app.get("/api/live/sources")
    async def get_live_sources():
        if __package__:
            from .live_session import discover_trial_source
        else:
            from live_session import discover_trial_source
        t22 = discover_trial_source(PROJECT_ROOT.parent, trial_id="trial22")
        t23 = discover_trial_source(PROJECT_ROOT.parent, trial_id="trial23")
        return JSONResponse({
            "sources": [
                {
                    "id": "camera",
                    "label": "真实相机",
                    "available": True,
                    "device": int(os.environ.get("EE318_CAMERA_DEVICE", "0")),
                },
                {
                    "id": "trial22",
                    "label": t22["label"],
                    "available": t22["available"],
                    "kind": t22["kind"],
                    "compression": t22["compression"],
                    "default_range": t22["default_range"],
                },
                {
                    "id": "trial23",
                    "label": t23["label"],
                    "available": t23["available"],
                    "kind": t23["kind"],
                    "compression": t23["compression"],
                    "default_range": t23["default_range"],
                },
            ]
        })

    @app.post("/api/live/start")
    async def start_live(payload: Optional[Dict[str, Any]] = Body(default=None)):
        if camera_session is None:
            raise HTTPException(status_code=503, detail="Camera service is not initialized; start the Web server lifespan first")
        opts = payload if isinstance(payload, dict) else {}
        source = str(opts.get("source") or "camera")
        start_frame = int(opts["start_frame"]) if opts.get("start_frame") is not None else None
        end_frame = int(opts["end_frame"]) if opts.get("end_frame") is not None else None
        realtime_pace = float(opts["realtime_pace"]) if opts.get("realtime_pace") is not None else 1.0
        try:
            ring_buffer.clear()
            return JSONResponse(await asyncio.to_thread(
                camera_session.start,
                source,
                start_frame,
                end_frame,
                realtime_pace,
            ))
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @app.post("/api/live/stop")
    async def stop_live():
        if camera_session is None:
            raise HTTPException(status_code=503, detail="Camera service is not initialized")
        try:
            state = await asyncio.to_thread(camera_session.stop)
            ring_buffer.clear()
            return JSONResponse(state)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @app.post("/api/live/record/start")
    async def start_live_recording():
        if camera_session is None:
            raise HTTPException(status_code=503, detail="Camera service is not initialized")
        try:
            return JSONResponse(await asyncio.to_thread(camera_session.start_recording))
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/live/record/stop")
    async def stop_live_recording():
        if camera_session is None:
            raise HTTPException(status_code=503, detail="Camera service is not initialized")
        try:
            return JSONResponse(await asyncio.to_thread(camera_session.stop_recording))
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.post("/api/live/record/pause-review")
    async def pause_recording_and_review():
        if camera_session is None:
            raise HTTPException(status_code=503, detail="Camera service is not initialized")
        try:
            return JSONResponse(await asyncio.to_thread(camera_session.pause_recording_and_review))
        except Exception as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.get("/api/clips")
    async def list_clips():
        if review_manager is not None:
            clips = await asyncio.to_thread(review_manager.list_clips)
        else:
            if __package__:
                from .offline_review import scan_clips_from_disk
            else:
                from offline_review import scan_clips_from_disk
            clips = await asyncio.to_thread(scan_clips_from_disk, BASE_DIR / "recordings")
        return JSONResponse({"clips": clips})

    @app.get("/api/clips/{clip_id}")
    async def get_clip(clip_id: str):
        if review_manager is None:
            if __package__:
                from .offline_review import scan_clips_from_disk
            else:
                from offline_review import scan_clips_from_disk
            for item in await asyncio.to_thread(scan_clips_from_disk, BASE_DIR / "recordings"):
                if item.get("clip_id") == clip_id:
                    return JSONResponse(item)
            raise HTTPException(status_code=404, detail=f"Clip not found: {clip_id}")
        try:
            return JSONResponse(await asyncio.to_thread(review_manager.get_clip, clip_id))
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Clip not found: {clip_id}")

    @app.post("/api/clips/{clip_id}/retry")
    async def retry_clip_review(clip_id: str):
        if review_manager is None:
            raise HTTPException(status_code=503, detail="Offline review service is not initialized")
        try:
            return JSONResponse(await asyncio.to_thread(review_manager.retry, clip_id))
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Clip not found: {clip_id}")
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @app.get("/api/clips/{clip_id}/results")
    async def get_clip_results(clip_id: str):
        if review_manager is None:
            raise HTTPException(status_code=503, detail="Offline review service is not initialized")
        try:
            return JSONResponse(await asyncio.to_thread(review_manager.get_results, clip_id))
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Clip not found: {clip_id}")

    @app.post("/api/telemetry/push")
    async def push_telemetry(payload: Dict[str, Any]):
        """供 TrackNet / run_demo.py / 离线脚本非阻塞推送最新遥测数据"""
        seq = ring_buffer.push(payload)
        return JSONResponse({"success": True, "seq": seq})

    @app.get("/api/telemetry/history")
    async def get_history(count: int = 30):
        """回溯查询环形信箱中最近 N 帧遥测历史"""
        history = ring_buffer.get_history(count)
        return JSONResponse({"count": len(history), "history": history})

    @app.post("/api/live/re-estimate-extrinsic")
    async def reestimate_live_extrinsic(payload: Optional[Dict[str, Any]] = Body(default=None)):
        if camera_session is None:
            raise HTTPException(status_code=503, detail="Camera service is not initialized")
        opts = payload if isinstance(payload, dict) else {}
        sample_count = int(opts.get("sample_count", 8))
        try:
            res = await asyncio.to_thread(camera_session.reestimate_extrinsic, sample_count)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc))
        if not res.get("success"):
            return JSONResponse(res, status_code=422)
        return JSONResponse(res)

    @app.post("/api/re-estimate")
    async def trigger_re_estimate():
        """Report unavailable until a real calibration worker is connected."""
        raise HTTPException(status_code=501, detail="Live extrinsic re-estimation is not integrated into the Web session")

    @app.post("/api/record")
    async def toggle_record(action: str = "start"):
        """Report unavailable until a real recording worker is connected."""
        raise HTTPException(status_code=501, detail="Use /api/live/record/start and /api/live/record/stop")

    @app.get("/api/files/csv")
    async def list_csv_files():
        """列出项目中可用的离线 7 列检测 CSV 结果文件"""
        results_dir = PROJECT_ROOT / "data"
        csv_files = []
        if results_dir.exists():
            for p in results_dir.glob("**/*.csv"):
                csv_files.append({
                    "name": p.name,
                    "rel_path": str(p.relative_to(PROJECT_ROOT)),
                    "size_bytes": p.stat().st_size
                })
        return JSONResponse({"files": csv_files})

    @app.get("/api/live/preview")
    async def live_preview(session: str, after: int = -1):
        """One JPEG with the metadata from exactly that capture frame."""
        if camera_session is None:
            raise HTTPException(status_code=503, detail="Start a real camera session first")
        try:
            payload = await asyncio.to_thread(camera_session.preview, session, after)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        headers = {"Cache-Control": "no-store"}
        if payload is None:
            return Response(status_code=204, headers=headers)
        jpeg, telemetry = payload
        headers["X-Frame-Telemetry"] = json.dumps(telemetry, ensure_ascii=True, separators=(",", ":"))
        return Response(jpeg, media_type="image/jpeg", headers=headers)

    @app.get("/api/video_feed")
    async def video_feed():
        """MJPEG from the active camera session, never a generated test frame."""
        camera = camera_session
        state = await asyncio.to_thread(camera.status) if camera is not None else None
        if not state or not state["running"]:
            raise HTTPException(status_code=503, detail="Start a real camera session first")

        async def frames():
            last = -1
            while True:
                try:
                    payload = await asyncio.to_thread(camera.preview, state["session_id"], last)
                except RuntimeError:
                    break
                if payload is None:
                    await asyncio.sleep(.01)
                    continue
                jpeg, telemetry = payload
                last = telemetry["frame"]
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        """全双工实时数据通道"""
        await websocket.accept()
        active_websockets.add(websocket)
        try:
            # 建立握手立即推送一次当前遥测快照
            latest = ring_buffer.get_latest()
            if latest:
                await websocket.send_text(json.dumps({"type": "telemetry", **latest}))

            while True:
                data = await websocket.receive_text()
                try:
                    msg = json.loads(data)
                except Exception:
                    continue

                action = msg.get("action") or msg.get("type")

                if action == "ping":
                    await websocket.send_text(json.dumps({
                        "type": "pong",
                        "time": time.time(),
                        "client_time": msg.get("client_time")
                    }))
                elif action == "re_estimate_pnp":
                    if camera_session is not None:
                        try:
                            res = await asyncio.to_thread(camera_session.reestimate_extrinsic)
                            await websocket.send_text(json.dumps({"type": "pnp_result", **res}))
                        except RuntimeError as exc:
                            await websocket.send_text(json.dumps({
                                "type": "operation_unavailable",
                                "action": action,
                                "message": str(exc),
                            }))
                    else:
                        await websocket.send_text(json.dumps({
                            "type": "operation_unavailable",
                            "action": action,
                            "message": "No real camera/recording worker is connected",
                        }))
                elif action in {"start_recording", "stop_recording"}:
                    await websocket.send_text(json.dumps({
                        "type": "operation_unavailable",
                        "action": action,
                        "message": "No real camera/recording worker is connected"
                    }))

        except WebSocketDisconnect:
            active_websockets.discard(websocket)
        except Exception:
            active_websockets.discard(websocket)

    # 挂载静态 Web 前端页面
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

else:
    app = None


def run_standalone(host="0.0.0.0", port=8000):
    """启动轻量 HTTP 服务"""
    if FASTAPI_AVAILABLE and app is not None:
        print(f"🚀 [EE318 Web Console] 启动 FastAPI 边缘服务: http://{host}:{port}")
        uvicorn.run(app, host=host, port=port, log_level="info")
    else:
        import http.server
        import socketserver
        os.chdir(str(STATIC_DIR))
        handler = http.server.SimpleHTTPRequestHandler
        print(f"🚀 [EE318 Web Console] (零依赖标准库模式) 启动静态服务: http://{host}:{port}")
        print(f"   局域网手机/iPad 请访问: http://<你的本机IP>:{port}")
        with socketserver.TCPServer((host, port), handler) as httpd:
            try:
                httpd.serve_forever()
            except KeyboardInterrupt:
                print("\n已优雅停止 Web 服务。")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="EE318 Tennis Trajectory Web Console Server")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址 (0.0.0.0 允许局域网多设备直连)")
    parser.add_argument("--port", type=int, default=8000, help="监听端口 (默认 8000)")
    args = parser.parse_args()

    run_standalone(host=args.host, port=args.port)
