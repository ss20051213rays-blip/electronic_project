# Edge Deployment Micro-Benchmarks & Same-Weight Verification

- **Platform**: `Darwin arm64` (CPU logical cores: `10`)
- **ONNX Runtime Providers**: `['CoreMLExecutionProvider', 'AzureExecutionProvider', 'CPUExecutionProvider']`

## 1. Same-Weight FP32 vs INT8 ONNX Latency (`tracknet_public_gray*`)

- Thread config: `intra_op_num_threads=4, inter_op_num_threads=1`, Provider: `CPUExecutionProvider`
- INT8 file-size reduction: **`-74.7%`** (`40.9 MiB -> 10.33 MiB`)

| Model | Size (MiB) | `640×360` Mean (ms) | `640×360` Median (ms) | `256×256` ROI Mean (ms) | `256×256` ROI Median (ms) | ROI Speedup |
|:---|---:|---:|---:|---:|---:|---:|
| `tracknet_public_gray_fp32` | 40.90 | 1021.20 | 1027.73 | 317.28 | 304.94 | **3.22×** |
| `tracknet_public_gray_int8` | 10.33 | 1460.90 | 1457.96 | 450.94 | 450.92 | **3.24×** |

## 2. ONNX Runtime `intra_op_num_threads` Sweep (`256×256` ROI, No OS Affinity Pinning)

| `intra_op_num_threads` | `inter_op_num_threads` | Mean (ms) | Median (ms) | P95 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 1 | 932.61 | 932.14 | 941.66 |
| 2 | 1 | 520.76 | 520.13 | 524.32 |
| 4 | 1 | 311.04 | 310.81 | 314.05 |
| 8 | 1 | 235.28 | 234.84 | 239.94 |

## 3. Offline Web Console Host CPU Overhead (`MonoBallTracker` @ 120 FPS Paced Loop)

- Web backend mode: **`stdlib_http`** | Includes MJPEG video stream: **`False`** | Poll rate: `30 Hz`
- Note: `Measures 120 FPS MonoBallTracker host CPU% without vs with offline web_ui (1x logical CPU core = 100%; excludes MJPEG camera frame encoding).`

| Condition | Achieved Loop FPS | Tracker CPU (%) | Web Server CPU (%) | Combined CPU (%) | Delta vs Off |
|:---|---:|---:|---:|---:|---:|
| **Web Off (Baseline)** | 119.98 | 207.36% | 0.00% | 207.36% | — |
| **Web On (`stdlib_http`)** | 119.97 | 206.16% | 2.01% | 208.17% | **`+0.81%`** |

## 4. Same-Weight FP32 vs INT8 Validation Check (`trackNet_public_gray/labels_val.csv`)

- Scope: **`evenly strided 20-sample smoke subset (NOT full-val F1)`** (`20 / 2288` rows)

| Model | Samples | TP | FP | TN | FN | Precision | Recall | F1 | Mean TP Err (px) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tracknet_public_gray.onnx` (FP32) | 20 | 18 | 0 | 2 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.63 |
| `tracknet_public_gray_int8.onnx` (INT8) | 20 | 18 | 0 | 2 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.74 |

- FP32 vs INT8 peak agreement: `18 / 20` exact matches; mean diff `0.222 px`, max diff `2.0 px`.
