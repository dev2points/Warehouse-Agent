# TỔNG HỢP KẾT QUẢ THỰC NGHIỆM — SMART WAREHOUSE AI CHALLENGE

> Tái lập 100% bằng lệnh `python run_experiments.py`.

## 1. Đánh giá chuẩn theo đề bài (3 bản đồ gốc × 10 seeds = 30 lượt, `slip = 0.2`)

| Phiên bản Agent | Success Rate | Mean Reward | Mean Steps | Mean Steps (Successful) | Va tường TB | Thời gian (30 lượt) |
|---|---:|---:|---:|---:|---:|---:|
| BFS (Baseline) | 100.0% | 11.163 | 18.37 | 18.37 | 1.90 | 0.063s |
| A* (Baseline) | 100.0% | 11.190 | 18.27 | 18.27 | 1.87 | 0.014s |
| Risk-Aware A* | 100.0% | 11.317 | 18.33 | 18.33 | 1.60 | 0.027s |
| MDP (VI) | 100.0% | 11.317 | 18.33 | 18.33 | 1.60 | 0.459s |
| Finite-MDP (dict) | 100.0% | 11.317 | 18.33 | 18.33 | 1.60 | 1.146s |
| agent.py (FH-MDP Opt) | 100.0% | 11.317 | 18.33 | 18.33 | 1.60 | 0.221s |

## 2. Đánh giá mở rộng trên toàn bộ 9 bản đồ (gồm `20×20`, `30×30`, `40×40` × 10 seeds = 90 lượt, `slip = 0.2`)

| Phiên bản Agent | Success Rate | Mean Reward | Mean Steps | Mean Steps (Succ) | Thời gian (90 lượt) | Thời gian `40×40` (10 lượt) |
|---|---:|---:|---:|---:|---:|---:|
| BFS (Baseline) | 100.0% | 9.758 | 41.53 | 41.53 | 0.56s | 0.22s |
| A* (Baseline) | 100.0% | 9.829 | 41.43 | 41.43 | 0.25s | 0.06s |
| Risk-Aware A* | 100.0% | 9.909 | 41.47 | 41.47 | 0.63s | 0.15s |
| MDP (VI) | 100.0% | 10.007 | 40.60 | 40.6 | 15.90s | 9.06s |
| Finite-MDP (dict) | 100.0% | 10.007 | 40.60 | 40.6 | 19.66s | 10.43s |
| agent.py (FH-MDP Opt) | 100.0% | 10.004 | 40.57 | 40.57 | 3.87s | 1.92s |

## 3. Thí nghiệm thay đổi điều kiện môi trường: `slip_probability` (9 bản đồ × 10 seeds = 90 lượt/mức)

| Phiên bản Agent | slip = 0.0 | slip = 0.1 | slip = 0.2 | slip = 0.3 | slip = 0.4 |
|---|---:|---:|---:|---:|---:|
| BFS (Baseline) | 100.0% (+13.04) | 100.0% (+11.67) | 100.0% (+9.76) | 87.8% (+6.05) | 74.4% (+2.17) |
| A* (Baseline) | 100.0% (+13.04) | 100.0% (+11.70) | 100.0% (+9.83) | 90.0% (+6.32) | 74.4% (+1.88) |
| Risk-Aware A* | 100.0% (+13.04) | 100.0% (+11.77) | 100.0% (+9.91) | 88.9% (+6.59) | 68.9% (+1.72) |
| MDP (VI) | 100.0% (+13.04) | 100.0% (+11.82) | 100.0% (+10.01) | 88.9% (+6.71) | 73.3% (+2.42) |
| Finite-MDP (dict) | 100.0% (+13.04) | 100.0% (+11.82) | 100.0% (+10.01) | 91.1% (+6.85) | 76.7% (+2.94) |
| agent.py (FH-MDP Opt) | 100.0% (+13.04) | 100.0% (+11.79) | 100.0% (+10.00) | 91.1% (+6.81) | 76.7% (+2.93) |

## 4. Thí nghiệm tham số `gamma` trên `agent.py` (9 bản đồ × 10 seeds)

| `gamma` | `slip = 0.3` (SR / Reward) | `slip = 0.4` (SR / Reward) |
|---:|---:|---:|
| 0.8 | 78.89% (4.297) | 56.67% (-1.636) |
| 0.9 | 83.33% (6.017) | 71.11% (2.119) |
| 0.95 | 87.78% (6.542) | 75.56% (2.892) |
| 0.99 | 90.00% (6.729) | 75.56% (2.808) |
| 0.999 | 91.11% (6.849) | 76.67% (2.938) |
| 1.0 | 91.11% (6.809) | 76.67% (2.927) |

## 5. Thí nghiệm giới hạn bước `max_steps` (6 bản đồ 8×8 × 15 seeds = 90 lượt, `slip = 0.35`)

| `max_steps` | A* Baseline | Risk-Aware A* | MDP (VI) | `agent.py` (FH-MDP) |
|---:|---:|---:|---:|---:|
| H = 20 | 10.0% (-0.16) | 11.1% (+0.04) | 12.2% (+0.20) | 12.2% (+0.29) |
| H = 25 | 26.7% (+1.05) | 22.2% (+0.69) | 27.8% (+1.34) | 31.1% (+1.54) |
| H = 30 | 50.0% (+3.02) | 51.1% (+3.25) | 55.6% (+3.77) | 54.4% (+3.59) |
| H = 40 | 83.3% (+5.85) | 84.4% (+6.17) | 84.4% (+6.27) | 85.6% (+6.28) |
| H = 60 | 100.0% (+7.40) | 100.0% (+7.62) | 100.0% (+7.73) | 100.0% (+7.72) |
| H = 100 | 100.0% (+7.40) | 100.0% (+7.62) | 100.0% (+7.73) | 100.0% (+7.73) |

## 6. Phân tích trường hợp thất bại, hành vi chưa tối ưu & giới hạn giải pháp

- **Case A (Thất bại Timeout của Baseline trên `warehouse_hard`, `slip=0.6`, seed 43):** `A*` thất bại sau `100` bước (va tường `55` lần, `R = -34.00`), trong khi `agent.py` **thành công** trong `78` bước (va tường `40` lần, `R = -13.85`).
- **Case B (Lợi thế của Finite-Horizon trên bản đồ lớn `warehouse_30x30`, `slip=0.3`, seed 2):** `mdp.py` (Infinite-Horizon không xét `steps_remaining`) bị **timeout 100 bước** (`R = -2.95`), còn `agent.py` tự động chuyển sang đường ngắn khi gần hết bước nên **giao hàng thành công** ở bước `93` (`R = 7.55`).
- **Case C (Hành vi chưa tối ưu ngay tại cấu hình chuẩn `warehouse_c`, `slip=0.2`, seed 17):** `A*` va tường `6` lần (`R = 8.75`), trong khi `agent.py` né hành lang sát tường nên chỉ va `3` lần (`R = 10.55`).
- **Case D (Giới hạn bất khả kháng của chính `agent.py` trên `warehouse_hard`, `slip=0.6`, seed 0):** Ngay cả chính sách tối ưu Bayes vẫn bị timeout ở bước `100` (`R = -17.30`) khi chuỗi kết quả trượt bất lợi xảy ra liên tiếp.

## 7. Lý do chọn phương pháp, tài nguyên tính toán & hướng cải thiện

- **Vì sao chọn Exact Finite-Horizon MDP thay vì RL (Q-Learning/DQN):** Đề cung cấp đầy đủ mô hình `(grid, slip_probability, rewards, steps_remaining)` và tạo `Agent()` mới mỗi episode. Giải quy hoạch động chính xác không cần dữ liệu huấn luyện, hội tụ tuyệt đối trong thời gian rất ngắn (~9 ms/ep trên 8×8, ~0.23 s/ep trên 40×40) và không có phương sai huấn luyện.
- **Tối ưu tài nguyên trong `agent.py`:** Dùng mảng chỉ số nguyên phẳng + gom nhánh trùng + `bytearray` giúp tăng tốc gấp **~5×–7.4×** so với bản dùng `dict` (`finite_mdp.py`), kèm fallback 3 tầng (`Finite-Horizon DP -> Gauss-Seidel VI -> Risk-Aware A*`).
- **Giới hạn & Hướng cải thiện:** (1) Phụ thuộc mô hình biết trước → có thể bổ sung ước lượng trực tuyến `p_slip` (Online Model-based RL) nếu xác suất trượt bị ẩn; (2) Bùng nổ không gian trạng thái nếu mở rộng nhiều kiện hàng `O(N * 2^k)` → kết hợp lập kế hoạch phân cấp hoặc MCTS; (3) Tối ưu kỳ vọng trung bình (risk-neutral) → có thể nghiên cứu Risk-Sensitive MDP (CVaR) hoặc Max-Success-Probability DP ở mức `slip` cực cao.
