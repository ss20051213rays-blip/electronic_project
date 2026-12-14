/**
 * stream_client.js - 局域网轻量 WebSocket 客户端与流式通信容灾自愈通道
 * 核心优化特性：
 * 1. 指数退避重连 (Exponential Backoff with Jitter)，防止雪崩与频繁重连风暴
 * 2. 连接状态机互斥锁 (isConnecting)，严格防止并发多重套接字句柄泄漏
 * 3. 心跳探测双向保活 (Ping/Pong Watchdog) 与网络卡死主动探测自愈
 * 4. 离线异常与网络断流时平滑向应用层分发优雅降级信号 (fallback)
 */

class StreamClient {
  constructor(onMessageCallback, onStatusChangeCallback) {
    this.onMessage = onMessageCallback;
    this.onStatusChange = onStatusChangeCallback;

    this.ws = null;
    this.isConnected = false;
    this.isConnecting = false;
    this.isManualClosed = false;

    // 指数退避参数 (毫秒)
    this.baseDelayMs = 1000;
    this.maxDelayMs = 10000;
    this.reconnectAttempts = 0;
    this.reconnectTimer = null;

    // 心跳与看门狗
    this.pingIntervalMs = 2000;
    this.pingTimer = null;
    this.lastPingTime = 0;
    this.lastActiveTime = 0;
    this.watchdogTimer = null;
    this.watchdogTimeoutMs = 6000; // 6秒无响应视为僵死连接
    this.latencyMs = 0;

    // 默认连接地址
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host || 'localhost:8000';
    this.serverUrl = `${protocol}//${host}/ws`;
  }

  connect(customUrl) {
    if (customUrl) this.serverUrl = customUrl;
    this.isManualClosed = false;

    // 互斥锁：防止多次并发执行 connect()
    if (this.isConnecting || (this.ws && this.ws.readyState === WebSocket.OPEN)) {
      return;
    }

    this.isConnecting = true;
    if (this.onStatusChange) this.onStatusChange('connecting', this.serverUrl);

    // 清理旧套接字
    this.cleanSocket();

    try {
      this.ws = new WebSocket(this.serverUrl);
      this.ws.binaryType = 'arraybuffer';

      this.ws.onopen = () => {
        this.isConnected = true;
        this.isConnecting = false;
        this.reconnectAttempts = 0; // 重置重试计数
        this.lastActiveTime = performance.now();

        if (this.onStatusChange) this.onStatusChange('connected', this.serverUrl);
        this.startHeartbeat();
      };

      this.ws.onmessage = (event) => {
        this.lastActiveTime = performance.now();

        if (typeof event.data === 'string') {
          try {
            const data = JSON.parse(event.data);
            if (data.type === 'pong') {
              this.latencyMs = Math.round(performance.now() - this.lastPingTime);
              const latEl = document.getElementById('metric-latency');
              if (latEl) latEl.textContent = `${this.latencyMs}ms`;
              return;
            }
            if (this.onMessage) this.onMessage(data);
          } catch (e) {
            console.warn('[StreamClient] JSON 解析异常:', e);
          }
        } else if (event.data instanceof ArrayBuffer) {
          // 二进制 MJPEG 视频帧
          const blob = new Blob([event.data], { type: 'image/jpeg' });
          if (typeof createImageBitmap !== 'undefined') {
            createImageBitmap(blob).then((bitmap) => {
              if (this.onMessage) {
                this.onMessage({ type: 'video_frame', bitmap: bitmap });
              }
            }).catch(() => {});
          }
        }
      };

      this.ws.onerror = (err) => {
        // 错误事件静默传递，由 onclose 统一进行退避重连与状态收口
      };

      this.ws.onclose = (evt) => {
        this.handleDisconnect();
      };
    } catch (err) {
      console.warn('[StreamClient] 初始连接尝试捕获异常:', err);
      this.handleDisconnect();
    }
  }

  handleDisconnect() {
    this.isConnected = false;
    this.isConnecting = false;
    this.stopHeartbeat();

    if (this.onStatusChange) {
      this.onStatusChange('disconnected');
    }

    if (!this.isManualClosed) {
      this.scheduleExponentialReconnect();
    }
  }

  scheduleExponentialReconnect() {
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }

    // 指数退避算法 + 随机抖动 (Jitter)
    this.reconnectAttempts++;
    const backoff = Math.min(
      this.maxDelayMs,
      this.baseDelayMs * Math.pow(1.6, Math.min(this.reconnectAttempts, 8))
    );
    const jitter = Math.random() * 500;
    const delay = Math.round(backoff + jitter);

    if (this.onStatusChange) {
      this.onStatusChange('reconnecting', { attempt: this.reconnectAttempts, delayMs: delay });
    }

    this.reconnectTimer = setTimeout(() => {
      this.connect();
    }, delay);
  }

  startHeartbeat() {
    this.stopHeartbeat();

    // 1. 定期 Ping
    this.pingTimer = setInterval(() => {
      if (this.ws && this.ws.readyState === WebSocket.OPEN) {
        this.lastPingTime = performance.now();
        this.ws.send(JSON.stringify({ type: 'ping', client_time: this.lastPingTime }));
      }
    }, this.pingIntervalMs);

    // 2. 看门狗超时检测 (若超过 6s 既无心跳亦无推流，判定套接字假死并主动重连)
    this.watchdogTimer = setInterval(() => {
      if (this.isConnected) {
        const idleTime = performance.now() - this.lastActiveTime;
        if (idleTime > this.watchdogTimeoutMs) {
          console.warn('[StreamClient] 心跳看门狗超时，判定连接断流，触发自愈重连');
          this.cleanSocket();
          this.handleDisconnect();
        }
      }
    }, 2000);
  }

  stopHeartbeat() {
    if (this.pingTimer) {
      clearInterval(this.pingTimer);
      this.pingTimer = null;
    }
    if (this.watchdogTimer) {
      clearInterval(this.watchdogTimer);
      this.watchdogTimer = null;
    }
  }

  cleanSocket() {
    if (this.ws) {
      try {
        this.ws.onopen = null;
        this.ws.onmessage = null;
        this.ws.onerror = null;
        this.ws.onclose = null;
        if (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING) {
          this.ws.close();
        }
      } catch (e) {}
      this.ws = null;
    }
  }

  disconnect() {
    this.isManualClosed = true;
    if (this.reconnectTimer) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.stopHeartbeat();
    this.cleanSocket();
    this.isConnected = false;
    this.isConnecting = false;
    if (this.onStatusChange) this.onStatusChange('disconnected');
  }

  sendCommand(action, payload = {}) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify({ action, ...payload }));
        return true;
      } catch (e) {
        console.warn('[StreamClient] 发送信令失败:', e);
      }
    }
    return false;
  }

  triggerReEstimatePnP() {
    return this.sendCommand('re_estimate_pnp');
  }

  toggleRecording(start) {
    return this.sendCommand(start ? 'start_recording' : 'stop_recording');
  }
}

window.StreamClient = StreamClient;
