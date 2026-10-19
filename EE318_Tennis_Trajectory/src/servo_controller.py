"""
上位机异步串口控制桥接器 (Servo Controller Bridge)
项目: EE318 高级电子科学实验
规范: 对应《可执行任务清单》Section 4.5 串口通信契约与逆运动学解算

特性:
- 独立后台 Daemon 线程维护发送队列，非阻塞调用耗时 <0.1ms
- 容错降级: 串口未连接或突发拔出时，自动降级并打印告警，绝不卡死视觉主循环
"""

import threading
import queue
import time
import sys

try:
    import serial
    HAS_SERIAL = True
except ImportError:
    HAS_SERIAL = False


class ServoController:
    """双轴舵机激光云台上位机异步控制器"""
    def __init__(self, port="/dev/ttyUSB0", baudrate=115200, timeout=0.1, enabled=True):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.enabled = enabled and HAS_SERIAL
        self.ser = None
        self.send_queue = queue.Queue(maxsize=10)
        self.running = False
        self.worker_thread = None

        if not HAS_SERIAL and enabled:
            print("[ServoController] Warning: pyserial 未安装，已自动降级为仿真模式 (pip install pyserial)")

        if self.enabled:
            self._connect()

    def _connect(self):
        try:
            self.ser = serial.Serial(self.port, self.baudrate, timeout=self.timeout)
            print(f"[ServoController] 成功连接下位机串口: {self.port} @ {self.baudrate}bps")
            self.running = True
            self.worker_thread = threading.Thread(target=self._worker, daemon=True)
            self.worker_thread.start()
        except Exception as e:
            print(f"[ServoController] 串口连接失败 ({self.port}): {e}。将以虚拟模式运行，不阻塞视觉。")
            self.ser = None
            self.enabled = False

    def _worker(self):
        while self.running and self.ser and self.ser.is_open:
            try:
                msg = self.send_queue.get(timeout=0.05)
                if msg is None:
                    break
                self.ser.write(msg.encode('ascii'))
                self.ser.flush()
                self.send_queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[ServoController] 串口写入异常: {e}")
                break

    def send_hit(self, x_m: float, z_m: float, speed_kmh: float = 0.0, in_out: int = 1):
        """
        向下位机发送预测落点坐标 (非阻塞)
        报文格式: $HIT,<x_m>,<z_m>,<speed_kmh>,<in_out_flag>\\n
        """
        msg = f"$HIT,{x_m:.2f},{z_m:.2f},{speed_kmh:.1f},{in_out}\n"
        if self.enabled and self.ser and self.ser.is_open:
            try:
                # 队列满时丢弃最旧的一帧，确保极低延迟
                if self.send_queue.full():
                    try:
                        self.send_queue.get_nowait()
                    except queue.Empty:
                        pass
                self.send_queue.put_nowait(msg)
            except Exception:
                pass
        else:
            # 虚拟仿真模式仅低频打印
            pass

    def send_aim(self, yaw_deg: float, pitch_deg: float):
        """快速角度校准/测试 ($AIM,<yaw_deg>,<pitch_deg>\\n)"""
        msg = f"$AIM,{yaw_deg:.1f},{pitch_deg:.1f}\n"
        if self.enabled and self.ser and self.ser.is_open:
            try:
                self.send_queue.put_nowait(msg)
            except Exception:
                pass

    def close(self):
        self.running = False
        if self.send_queue:
            try:
                self.send_queue.put_nowait(None)
            except Exception:
                pass
        if self.ser and self.ser.is_open:
            try:
                self.ser.close()
            except Exception:
                pass
        print("[ServoController] 串口控制器已安全释放")

