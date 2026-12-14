"""
test_stage6_server_and_protocols.py - 阶段六：FastAPI 边缘服务、TelemetryRingBuffer 线程安全信箱及 WebSocket 流式协议验证
"""

import os
import sys
import time
import json
import asyncio
import threading
from pathlib import Path
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
EE318_DIR = ROOT_DIR / "EE318_Tennis_Trajectory"
WEB_UI_DIR = EE318_DIR / "web_ui"

# 引入 server 模块
sys.path.insert(0, str(WEB_UI_DIR))
from server.app import TelemetryRingBuffer, app, FASTAPI_AVAILABLE

try:
    from starlette.testclient import TestClient
    TESTCLIENT_AVAILABLE = True
except ImportError:
    TESTCLIENT_AVAILABLE = False


class TestTelemetryRingBuffer:
    """测试解耦信箱 TelemetryRingBuffer 的线程安全与容量约束"""

    def test_buffer_capacity_and_sequence(self):
        buf = TelemetryRingBuffer(capacity=10)
        assert len(buf.buffer) == 0

        # 推入 15 个数据包
        for i in range(15):
            seq = buf.push({"index": i, "val": i * 2})
            assert seq == i + 1

        # 验证容量被严格约束在 10
        assert len(buf.buffer) == 10
        latest = buf.get_latest()
        assert latest is not None
        assert latest["index"] == 14
        assert latest["seq"] == 15
        assert "received_at" in latest

        # 验证回溯获取最近 5 帧
        history_5 = buf.get_history(5)
        assert len(history_5) == 5
        assert history_5[0]["index"] == 10
        assert history_5[-1]["index"] == 14

    def test_thread_safety_concurrent_pushes(self):
        """测试多线程并发写入时无数据竞争与序号连续递增"""
        buf = TelemetryRingBuffer(capacity=100)
        num_threads = 4
        pushes_per_thread = 50

        def worker(worker_id):
            for i in range(pushes_per_thread):
                buf.push({"worker": worker_id, "step": i})

        threads = [threading.Thread(target=worker, args=(t,)) for t in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert buf.seq_counter == num_threads * pushes_per_thread
        assert len(buf.buffer) == 100


@pytest.mark.skipif(not (FASTAPI_AVAILABLE and TESTCLIENT_AVAILABLE), reason="FastAPI or TestClient not available")
class TestFastAPIServerEndpoints:
    """测试 FastAPI 边缘服务端点与数据流通道"""

    @pytest.fixture(autouse=True)
    def setup_client(self):
        self.client = TestClient(app)

    def test_get_status_endpoint(self):
        resp = self.client.get("/api/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "online"
        assert "active_clients" in data
        assert "ring_buffer_size" in data

    def test_push_and_history_telemetry(self):
        sample_packet = {
            "ball_2d": {"u": 1280, "v": 720, "confidence": 0.98},
            "ball_3d": {"x": 1.2, "y": 0.8, "z": 4.5},
            "prediction": {"verdict": "IN", "x_land": 1.1, "z_land": 5.2}
        }
        push_resp = self.client.post("/api/telemetry/push", json=sample_packet)
        assert push_resp.status_code == 200
        data = push_resp.json()
        assert data["success"] is True
        assert "seq" in data

        # 从 history 接口获取
        hist_resp = self.client.get("/api/telemetry/history?count=5")
        assert hist_resp.status_code == 200
        hist_data = hist_resp.json()
        assert hist_data["count"] > 0
        latest_item = hist_data["history"][-1]
        assert latest_item["ball_2d"]["u"] == 1280

    def test_re_estimate_and_record_endpoints(self):
        resp_pnp = self.client.post("/api/re-estimate")
        assert resp_pnp.status_code == 200
        assert resp_pnp.json()["success"] is True

        resp_rec_start = self.client.post("/api/record?action=start")
        assert resp_rec_start.status_code == 200
        assert resp_rec_start.json()["recording"] is True

        resp_rec_stop = self.client.post("/api/record?action=stop")
        assert resp_rec_stop.status_code == 200
        assert resp_rec_stop.json()["recording"] is False

    def test_csv_file_list_endpoint(self):
        resp = self.client.get("/api/files/csv")
        assert resp.status_code == 200
        assert "files" in resp.json()

    def test_video_feed_headers(self):
        """测试 MJPEG 视频流响应头遵循 multipart/x-mixed-replace 标准"""
        with self.client.stream("GET", "/api/video_feed") as response:
            assert response.status_code == 200
            content_type = response.headers.get("content-type", "")
            assert "multipart/x-mixed-replace" in content_type

    def test_websocket_ping_pong(self):
        """测试 WebSocket 全双工通信与 Ping/Pong 心跳协议"""
        with self.client.websocket_connect("/ws") as ws:
            # 建立握手会收到一条初始 telemetry
            init_msg = ws.receive_text()
            init_data = json.loads(init_msg)
            assert init_data["type"] == "telemetry"

            # 发送 Ping
            t_send = time.time()
            ws.send_text(json.dumps({"type": "ping", "client_time": t_send}))

            # 接收 Pong
            pong_msg = ws.receive_text()
            pong_data = json.loads(pong_msg)
            assert pong_data["type"] == "pong"
            assert pong_data["client_time"] == t_send
