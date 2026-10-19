# ESP32 双轴舵机激光云台固件 (ESP32 Laser Gimbal Firmware)

本目录为 EE318 方案一“机电一体化闭环：双轴舵机激光落点实体指引”的嵌入式下位机工程。

## 1. 硬件连接规范

| 设备引脚 | ESP32-WROOM-32 开发板引脚 | 功能说明 | 供电建议 |
|---|---|---|---|
| **水平航向舵机 (Yaw)** | GPIO 18 (PWM) | 控制云台水平 0°~180° 偏转 | 建议使用 5V 2A 独立供电（共地 GND） |
| **垂直俯仰舵机 (Pitch)** | GPIO 19 (PWM) | 控制云台垂直 5°~85° 俯仰 | 避免舵机大电流冲击造成 ESP32 重启 |
| **5V 绿光激光发射头** | GPIO 23 (Switch) | 点亮/熄灭高亮绿光光斑 | 经 NPN 三极管或 MOS 管驱动 |
| **串口通信 (USB/UART)** | MicroUSB / Type-C 接口 | 与 EdgePC 上位机全双工通信 | 波特率 115200 bps |

## 2. 编译与烧录指南

1. 打开 **Arduino IDE**（版本 ≥ 2.0）；
2. 在“开发板管理器”中安装 `esp32 by Espressif Systems`；
3. 选择开发板：`ESP32 Dev Module`；
4. 端口选择对应的 USB 串口（如 `/dev/cu.usbserial-xxx` 或 `/dev/ttyUSB0`）；
5. 点击 **上传 (Upload)** 完成固件烧录。

## 3. 通信与自检协议

- **自检回中**：开机后自动将云台回正至偏航 90°、俯仰 45°，并在串口输出 `$READY,GIMBAL_ACTIVE`。
- **上位机通信指令**：
  - `$HIT,<x_m>,<z_m>,<speed_kmh>,<in_out_flag>\n`：触发落点指向与激光打点。
  - `$AIM,<yaw_deg>,<pitch_deg>\n`：测试校准指定角度。
  - `$PING\n`：心跳探测，返回 `$PONG\n`。

