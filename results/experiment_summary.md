# TỔNG HỢP KẾT QUẢ THỰC NGHIỆM — SMART WAREHOUSE AI CHALLENGE

> Tái lập hoàn toàn bằng lệnh `python run_experiments.py` (sử dụng `agent.py` bản Finite-Horizon MDP dùng `dict`, `gamma = 0.999`).

## 1. Đánh giá chuẩn theo đề bài (3 bản đồ gốc × 10 seeds = 30 lượt, `slip = 0.2`)

| Phiên bản Agent | Success Rate | Mean Reward | Mean Steps | Mean Steps (Successful) | Va tường TB | Thời gian (30 lượt) |
|---|---:|---:|---:|---:|---:|---:|
| BFS (Baseline) | 100.0% | 11.163 | 18.37 | 18.37 | 1.90 | 0.026s |
| A* (Baseline) | 100.0% | 11.190 | 18.27 | 18.27 | 1.87 | 0.026s |
| Risk-Aware A* | 100.0% | 11.317 | 18.33 | 18.33 | 1.60 | 0.046s |
| MDP (Value Iteration) | 100.0% | 11.317 | 18.33 | 18.33 | 1.60 | 0.623s |
| Risk-Aware MDP | 100.0% | 11.317 | 18.33 | 18.33 | 1.60 | 0.771s |
| agent.py (Finite-Horizon MDP) | 100.0% | 11.317 | 18.33 | 18.33 | 1.60 | 1.155s |

## 2. Đánh giá mở rộng tách riêng trên 9 bản đồ (gồm `20×20`, `30×30`, `40×40` × 10 seeds = 90 lượt, `slip = 0.2`)

| Phiên bản Agent | Success Rate | Mean Reward | Mean Steps | Mean Steps (Successful) | Va tường TB | Thời gian (90 lượt) |
|---|---:|---:|---:|---:|---:|---:|
| BFS (Baseline) | 100.0% | 9.758 | 41.53 | 41.53 | 4.24 | 0.58s |
| A* (Baseline) | 100.0% | 9.829 | 41.43 | 41.43 | 4.12 | 0.27s |
| Risk-Aware A* | 100.0% | 9.909 | 41.47 | 41.47 | 3.96 | 0.74s |
| MDP (Value Iteration) | 100.0% | 10.007 | 40.60 | 40.60 | 3.93 | 16.24s |
| Risk-Aware MDP | 100.0% | 10.007 | 40.60 | 40.60 | 3.93 | 31.43s |
| agent.py (Finite-Horizon MDP) | 100.0% | 10.007 | 40.60 | 40.60 | 3.93 | 18.86s |

## 3. Thí nghiệm thay đổi điều kiện môi trường: `slip_probability`

### 3.1. Trên 3 bản đồ gốc × 10 seeds = 30 lượt/mức

| `slip` | Phiên bản Agent | Success Rate | Mean Reward | Mean Steps | Mean Steps (Successful) |
|---:|---|---:|---:|---:|---:|
| 0.0 | BFS (Baseline) | 100.0% | 12.550 | 14.00 | 14.00 |
| 0.0 | A* (Baseline) | 100.0% | 12.550 | 14.00 | 14.00 |
| 0.0 | Risk-Aware A* | 100.0% | 12.550 | 14.00 | 14.00 |
| 0.0 | MDP (Value Iteration) | 100.0% | 12.550 | 14.00 | 14.00 |
| 0.0 | agent.py (Finite-Horizon MDP) | 100.0% | 12.550 | 14.00 | 14.00 |
| 0.1 | BFS (Baseline) | 100.0% | 11.883 | 16.00 | 16.00 |
| 0.1 | A* (Baseline) | 100.0% | 11.937 | 15.97 | 15.97 |
| 0.1 | Risk-Aware A* | 100.0% | 12.003 | 16.13 | 16.13 |
| 0.1 | MDP (Value Iteration) | 100.0% | 12.003 | 16.13 | 16.13 |
| 0.1 | agent.py (Finite-Horizon MDP) | 100.0% | 12.003 | 16.13 | 16.13 |
| 0.2 | BFS (Baseline) | 100.0% | 11.163 | 18.37 | 18.37 |
| 0.2 | A* (Baseline) | 100.0% | 11.190 | 18.27 | 18.27 |
| 0.2 | Risk-Aware A* | 100.0% | 11.317 | 18.33 | 18.33 |
| 0.2 | MDP (Value Iteration) | 100.0% | 11.317 | 18.33 | 18.33 |
| 0.2 | agent.py (Finite-Horizon MDP) | 100.0% | 11.317 | 18.33 | 18.33 |
| 0.3 | BFS (Baseline) | 100.0% | 9.470 | 23.13 | 23.13 |
| 0.3 | A* (Baseline) | 100.0% | 9.650 | 24.50 | 24.50 |
| 0.3 | Risk-Aware A* | 100.0% | 9.903 | 23.97 | 23.97 |
| 0.3 | MDP (Value Iteration) | 100.0% | 9.783 | 22.83 | 22.83 |
| 0.3 | agent.py (Finite-Horizon MDP) | 100.0% | 9.723 | 23.10 | 23.10 |
| 0.4 | BFS (Baseline) | 100.0% | 7.837 | 28.63 | 28.63 |
| 0.4 | A* (Baseline) | 100.0% | 7.703 | 30.47 | 30.47 |
| 0.4 | Risk-Aware A* | 100.0% | 7.757 | 31.27 | 31.27 |
| 0.4 | MDP (Value Iteration) | 100.0% | 7.943 | 28.57 | 28.57 |
| 0.4 | agent.py (Finite-Horizon MDP) | 100.0% | 7.950 | 29.17 | 29.17 |

### 3.2. Trên toàn bộ 9 bản đồ × 10 seeds = 90 lượt/mức

| `slip` | Phiên bản Agent | Success Rate | Mean Reward | Mean Steps | Mean Steps (Successful) |
|---:|---|---:|---:|---:|---:|
| 0.0 | BFS (Baseline) | 100.0% | 13.044 | 29.89 | 29.89 |
| 0.0 | A* (Baseline) | 100.0% | 13.044 | 29.89 | 29.89 |
| 0.0 | Risk-Aware A* | 100.0% | 13.044 | 29.89 | 29.89 |
| 0.0 | MDP (Value Iteration) | 100.0% | 13.044 | 29.89 | 29.89 |
| 0.0 | agent.py (Finite-Horizon MDP) | 100.0% | 13.044 | 29.89 | 29.89 |
| 0.1 | BFS (Baseline) | 100.0% | 11.667 | 34.72 | 34.72 |
| 0.1 | A* (Baseline) | 100.0% | 11.700 | 34.83 | 34.83 |
| 0.1 | Risk-Aware A* | 100.0% | 11.771 | 35.12 | 35.12 |
| 0.1 | MDP (Value Iteration) | 100.0% | 11.820 | 34.58 | 34.58 |
| 0.1 | agent.py (Finite-Horizon MDP) | 100.0% | 11.820 | 34.58 | 34.58 |
| 0.2 | BFS (Baseline) | 100.0% | 9.758 | 41.53 | 41.53 |
| 0.2 | A* (Baseline) | 100.0% | 9.829 | 41.43 | 41.43 |
| 0.2 | Risk-Aware A* | 100.0% | 9.909 | 41.47 | 41.47 |
| 0.2 | MDP (Value Iteration) | 100.0% | 10.007 | 40.60 | 40.60 |
| 0.2 | agent.py (Finite-Horizon MDP) | 100.0% | 10.007 | 40.60 | 40.60 |
| 0.3 | BFS (Baseline) | 87.8% | 6.051 | 49.50 | 42.47 |
| 0.3 | A* (Baseline) | 90.0% | 6.322 | 49.87 | 44.30 |
| 0.3 | Risk-Aware A* | 88.9% | 6.592 | 50.14 | 43.91 |
| 0.3 | MDP (Value Iteration) | 88.9% | 6.706 | 48.87 | 42.48 |
| 0.3 | agent.py (Finite-Horizon MDP) | 91.1% | 6.849 | 48.47 | 43.44 |
| 0.4 | BFS (Baseline) | 74.4% | 2.169 | 55.83 | 40.67 |
| 0.4 | A* (Baseline) | 74.4% | 1.882 | 56.68 | 41.81 |
| 0.4 | Risk-Aware A* | 68.9% | 1.721 | 57.88 | 38.85 |
| 0.4 | MDP (Value Iteration) | 73.3% | 2.423 | 55.77 | 39.68 |
| 0.4 | agent.py (Finite-Horizon MDP) | 76.7% | 2.938 | 55.61 | 42.10 |

## 4. Thí nghiệm thay đổi tham số `gamma` trên `agent.py` (9 bản đồ × 10 seeds = 90 lượt, `slip = 0.3`)

| `gamma` | Success Rate | Mean Reward | Mean Steps | Mean Steps (Successful) |
|---:|---:|---:|---:|---:|
| 0.8 | 78.89% | 4.297 | 52.20 | 39.41 |
| 0.9 | 83.33% | 6.017 | 48.86 | 38.63 |
| 0.95 | 87.78% | 6.542 | 48.76 | 41.62 |
| 0.99 | 90.00% | 6.729 | 48.38 | 42.64 |
| 0.999 | 91.11% | 6.849 | 48.47 | 43.44 |
| 1.0 | 91.11% | 6.831 | 48.64 | 43.63 |

## 5. Thí nghiệm giới hạn bước `max_steps` (6 bản đồ 8×8 × 15 seeds = 90 lượt, `slip = 0.35`)

| `max_steps` | Phiên bản Agent | Success Rate | Mean Reward | Mean Steps | Mean Steps (Successful) |
|---:|---|---:|---:|---:|---:|
| 20 | A* (Baseline) | 10.0% | -0.159 | 19.76 | 17.56 |
| 20 | Risk-Aware A* | 11.1% | 0.038 | 19.77 | 17.90 |
| 20 | MDP (Value Iteration) | 12.2% | 0.200 | 19.73 | 17.82 |
| 20 | agent.py (Finite-Horizon MDP) | 12.2% | 0.289 | 19.72 | 17.73 |
| 25 | A* (Baseline) | 26.7% | 1.047 | 23.99 | 21.21 |
| 25 | Risk-Aware A* | 22.2% | 0.690 | 24.02 | 20.60 |
| 25 | MDP (Value Iteration) | 27.8% | 1.339 | 23.84 | 20.84 |
| 25 | agent.py (Finite-Horizon MDP) | 31.1% | 1.540 | 23.90 | 21.46 |
| 30 | A* (Baseline) | 50.0% | 3.019 | 27.19 | 24.38 |
| 30 | Risk-Aware A* | 51.1% | 3.255 | 27.29 | 24.70 |
| 30 | MDP (Value Iteration) | 55.6% | 3.769 | 26.88 | 24.38 |
| 30 | agent.py (Finite-Horizon MDP) | 54.4% | 3.576 | 26.81 | 24.14 |
| 40 | A* (Baseline) | 83.3% | 5.846 | 30.43 | 28.52 |
| 40 | Risk-Aware A* | 84.4% | 6.170 | 30.36 | 28.58 |
| 40 | MDP (Value Iteration) | 84.4% | 6.270 | 29.70 | 27.80 |
| 40 | agent.py (Finite-Horizon MDP) | 85.6% | 6.268 | 29.51 | 27.74 |
| 60 | A* (Baseline) | 100.0% | 7.404 | 31.23 | 31.23 |
| 60 | Risk-Aware A* | 100.0% | 7.622 | 31.22 | 31.22 |
| 60 | MDP (Value Iteration) | 100.0% | 7.729 | 30.49 | 30.49 |
| 60 | agent.py (Finite-Horizon MDP) | 100.0% | 7.718 | 30.49 | 30.49 |
| 100 | A* (Baseline) | 100.0% | 7.404 | 31.23 | 31.23 |
| 100 | Risk-Aware A* | 100.0% | 7.622 | 31.22 | 31.22 |
| 100 | MDP (Value Iteration) | 100.0% | 7.729 | 30.49 | 30.49 |
| 100 | agent.py (Finite-Horizon MDP) | 100.0% | 7.736 | 30.48 | 30.48 |
