/*
 * ESP32 双轴舵机激光落点实体指引固件
 * 项目: EE318 高级电子科学实验 - 网球单目 3D 轨迹重构与激光落点实体指引系统
 * 协议规范参考: 可执行任务清单 Section 4.5
 * 
 * 【VS Code 提示说明】
 * 若在普通文本编辑器 (如 VS Code) 中出现 "无法打开源文件 Arduino.h" 警告，
 * 属于缺少单片机工具链的伪报错。请直接使用官方【Arduino IDE 2.x】打开本文件编译烧录，
 * 或在 VS Code 中安装 Arduino / PlatformIO 插件。
 */

#include <Arduino.h>
#include <math.h>

// ----------------- 引脚定义 (双模自适应) -----------------
// 自动区分 ESP32-S3 (规避 USB 引脚 GPIO 19/20 以及不存在的 GPIO 23) 与经典 ESP32
#if defined(CONFIG_IDF_TARGET_ESP32S3) || defined(ARDUINO_ESP32S3_DEV)
// ESP32-S3 专用引脚映射 (如 N16R8 开发板)
#define PIN_SERVO_YAW    4    // 水平航向舵机 PWM 引脚
#define PIN_SERVO_PITCH  5    // 垂直俯仰舵机 PWM 引脚
#define PIN_LASER        6    // 5V 绿光激光发射控制引脚 (高电平点亮)
#else
// 经典 ESP32 (ESP32-WROOM-32) 默认引脚映射
#define PIN_SERVO_YAW    18   // 水平航向舵机 PWM 引脚
#define PIN_SERVO_PITCH  19   // 垂直俯仰舵机 PWM 引脚
#define PIN_LASER        23   // 5V 绿光激光发射控制引脚 (高电平点亮)
#endif

// ----------------- PWM 参数 (MG90S 50Hz) -----------------
#define PWM_FREQ         50     // 50Hz 周期 20ms
#define PWM_RES          16     // 16位精度 (0 ~ 65535)
#define CH_YAW           0
#define CH_PITCH         1

#define MIN_PULSE_US     500    // 0度对应 500us
#define MAX_PULSE_US     2500   // 180度对应 2500us

// 适配 ESP32 Arduino Core 3.x (新 API: ledcAttach) 与 Core 2.x (旧 API: ledcSetup)
#if defined(ESP_ARDUINO_VERSION_MAJOR) && (ESP_ARDUINO_VERSION_MAJOR >= 3)
#define USE_LEDC_V3 1
#else
#define USE_LEDC_V3 0
#endif

// ----------------- 云台物理基准位置 (米) -----------------
// 假设云台架设在三脚架托盘，场地绝对坐标:
float gimbal_x = 0.0;
float gimbal_y = 1.2;  // 高度 1.2 米
float gimbal_z = 0.0;

// 当前目标角度
float cur_yaw = 90.0;
float cur_pitch = 45.0;

// 将角度 (0~180) 转换为 16位 PWM Duty
uint32_t angleToDuty(float angle) {
    if (angle < 0.0) angle = 0.0;
    if (angle > 180.0) angle = 180.0;
    float us = MIN_PULSE_US + (angle / 180.0) * (MAX_PULSE_US - MIN_PULSE_US);
    // 20000us 对应 65535
    return (uint32_t)((us / 20000.0) * 65535.0);
}

void setGimbalAngles(float yaw, float pitch) {
    // 限位保护
    if (yaw < 10.0) yaw = 10.0;
    if (yaw > 170.0) yaw = 170.0;
    if (pitch < 5.0) pitch = 5.0;
    if (pitch > 85.0) pitch = 85.0;

    cur_yaw = yaw;
    cur_pitch = pitch;

#if USE_LEDC_V3
    ledcWrite(PIN_SERVO_YAW, angleToDuty(cur_yaw));
    ledcWrite(PIN_SERVO_PITCH, angleToDuty(cur_pitch));
#else
    ledcWrite(CH_YAW, angleToDuty(cur_yaw));
    ledcWrite(CH_PITCH, angleToDuty(cur_pitch));
#endif
}

// 空间逆运动学 (Inverse Kinematics) 解算
void solveIKAndAim(float target_x, float target_z) {
    float dx = target_x - gimbal_x;
    float dy = 0.0 - gimbal_y; // 目标在地面 y=0
    float dz = target_z - gimbal_z;

    // 水平偏航角 (相对于 X-Z 平面)
    float rad_yaw = atan2(dz, dx);
    float deg_yaw = rad_yaw * 180.0 / M_PI;

    // 转换为 0~180 度物理舵机角度 (以正前方 90 度为基准)
    float servo_yaw = 90.0 - deg_yaw;

    // 垂直俯仰角 (向下俯视为正)
    float ground_dist = sqrt(dx * dx + dz * dz);
    float rad_pitch = atan2(-dy, ground_dist);
    float deg_pitch = rad_pitch * 180.0 / M_PI;

    // 舵机俯仰角度映射
    float servo_pitch = deg_pitch;

    setGimbalAngles(servo_yaw, servo_pitch);
}

void setup() {
    Serial.begin(115200);
    while (!Serial && millis() < 2000);

    // 激光控制引脚
    pinMode(PIN_LASER, OUTPUT);
    digitalWrite(PIN_LASER, HIGH); // 默认开启激光

    // 配置 LEDC PWM (自适应 Core 2.x 与 3.x)
#if USE_LEDC_V3
    ledcAttach(PIN_SERVO_YAW, PWM_FREQ, PWM_RES);
    ledcAttach(PIN_SERVO_PITCH, PWM_FREQ, PWM_RES);
#else
    ledcSetup(CH_YAW, PWM_FREQ, PWM_RES);
    ledcAttachPin(PIN_SERVO_YAW, CH_YAW);

    ledcSetup(CH_PITCH, PWM_FREQ, PWM_RES);
    ledcAttachPin(PIN_SERVO_PITCH, CH_PITCH);
#endif

    // 回中校准
    setGimbalAngles(90.0, 45.0);
    Serial.println("$READY,GIMBAL_ACTIVE\n");
}

String rx_buffer = "";

void processCommand(String cmd) {
    cmd.trim();
    if (cmd.startsWith("$HIT,")) {
        // $HIT,<x_m>,<z_m>,<speed_kmh>,<in_out_flag>
        int idx1 = cmd.indexOf(',', 5);
        int idx2 = cmd.indexOf(',', idx1 + 1);
        int idx3 = cmd.indexOf(',', idx2 + 1);
        if (idx1 > 0 && idx2 > 0) {
            float x = cmd.substring(5, idx1).toFloat();
            float z = cmd.substring(idx1 + 1, idx2).toFloat();
            solveIKAndAim(x, z);
            Serial.printf("$ACK,HIT,%.2f,%.2f,YAW=%.1f,PITCH=%.1f\n", x, z, cur_yaw, cur_pitch);
        }
    } else if (cmd.startsWith("$AIM,")) {
        // $AIM,<yaw_deg>,<pitch_deg>
        int idx1 = cmd.indexOf(',', 5);
        if (idx1 > 0) {
            float yaw = cmd.substring(5, idx1).toFloat();
            float pitch = cmd.substring(idx1 + 1).toFloat();
            setGimbalAngles(yaw, pitch);
            Serial.printf("$ACK,AIM,YAW=%.1f,PITCH=%.1f\n", cur_yaw, cur_pitch);
        }
    } else if (cmd == "$PING") {
        Serial.println("$PONG\n");
    }
}

void loop() {
    while (Serial.available()) {
        char c = (char)Serial.read();
        if (c == '\n' || c == '\r') {
            if (rx_buffer.length() > 0) {
                processCommand(rx_buffer);
                rx_buffer = "";
            }
        } else {
            rx_buffer += c;
        }
    }
}


