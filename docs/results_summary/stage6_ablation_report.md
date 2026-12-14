# Stage 6 50-Trajectory Synthetic Ablation Study (E0–E4)

- Trajectories: **50** (seed `42`, elapsed `13.98 s`)
- Resolution: `1280x720` -> TrackNet `640x360` (`384x216` adaptive ROI)

## Ablation Matrix Results

| Config | Recall | Far Recall | Precision | FP Reject | Frag Rate | High-Speed Jitter (px) | 3D RMSE (m) | Landing RMSE (m) | Lead Time (s) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **E0** | 49.70% | 23.75% | 71.01% | 58.41% | 100.00% | 2.853 | 4.9852 | 7.5546 | 0.919 |
| **E1** | 74.97% | 75.44% | 85.10% | 70.57% | 92.00% | 2.636 | 4.3452 | 3.9109 | 0.014 |
| **E2** | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 2.762 | 0.0554 | 0.0473 | 0.387 |
| **E3** | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.495 | 0.0275 | 0.0311 | 0.519 |
| **E4** | 100.00% | 100.00% | 100.00% | 100.00% | 0.00% | 0.466 | 0.0298 | 0.0331 | 0.481 |

## Gate G2-a Acceptance Verification

- E1 vs E0 Far-Ball Recall Gain: **+51.70%** (`>= 12.0%` -> PASS)
- E2 Occlusion Fragmentation Rate: **0.00%** (`< 5.0%` -> PASS)
- E3 High-Speed Jitter Std: **0.495 px** (`< 1.5 px`, reduction **82.7%** `>= 70%` -> PASS)
- E4 False-Positive Rejection: **100.00%** (`>= 98.0%` -> PASS)
- E4 Fragmentation: **0.00%** (`== 0%` -> PASS)
- E4 3D Trajectory RMSE: **0.0298 m** (`<= 0.08 m` -> PASS)
- E4 Ground Landing RMSE: **0.0331 m** (`<= 0.15 m` -> PASS)
- Overall Gate G2-a: **PASS**
