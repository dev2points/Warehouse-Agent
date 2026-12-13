# Báo cáo kỹ thuật: Finite-Horizon MDP Agent (`finite_mdp.py`)

## 1. Mục tiêu và ý tưởng cốt lõi
Các agent Value Iteration thông thường (`mdp.py`, `mdp_2_phase.py`) giải bài toán **Infinite-Horizon MDP**, chỉ ánh xạ trạng thái $s = (r, c, \text{carrying}) \mapsto a$ mà không xét đến giới hạn bước `max_steps = 100`. Trên các bản đồ lớn (`warehouse_20x20`, `warehouse_30x30`, `warehouse_40x40`) hoặc khi tỷ lệ trượt cao (`slip_probability = 0.3`), nếu agent mất nhiều bước ở đầu ván, chính sách tĩnh có thể vẫn đi đường vòng an toàn thay vì tăng tốc về đích trước khi hết giờ (`timeout`).

`finite_mdp.py` giải quyết điểm này bằng **Finite-Horizon Dynamic Programming (Quy hoạch động hữu hạn bước)**: tính một chính sách phụ thuộc thời gian $\pi_t^*(s)$ với $t = \text{steps\_remaining} \in \{1, \dots, H\}$.

---

## 2. Mô hình toán học & Thuật toán

- **Không gian trạng thái:**
  $$S = \{(r, c, \text{carrying}) \mid \text{grid}[r][c] \neq \text{'\#'},\ \text{carrying} \in \{\text{False}, \text{True}\}\}$$
- **Hàm chuyển trạng thái & phần thưởng (`_transitions`):**
  - Hướng chỉ định có xác suất $1 - p$; hai hướng vuông góc (`PERPENDICULAR_ACTIONS`) mỗi hướng có xác suất $p/2$.
  - Tính đầy đủ các thành phần thưởng đọc từ `obs['rewards']`: `step` ($-0.10$), `collision` ($-0.50$ khi đâm biên/`#`), `pickup` ($+2.00$), `delivery` ($+10.00$), và `shaping_weight` ($0.15 \times (\text{old\_dist} - \text{new\_dist})$ khi không chuyển giai đoạn `not picked_up`).
- **Quy hoạch động ngược (Backward Induction — `_solve_finite_horizon`):**
  - Khởi tạo biên: $V_0(s) = 0.0$ với mọi $s \in S$.
  - Với $t = 1, 2, \dots, H$ ($H = \text{steps\_remaining}$ tại thời điểm `reset`, mặc định `100`):
    - Nếu $s$ là trạng thái kết thúc (`carrying == True` và $(r, c) = \text{goal}$): $V_t(s) = 0.0$.
    - Ngược lại:
      $$Q_t(s, a) = \sum_{(p, s', r, \text{done}) \in T(s, a)} p \cdot \Big(r + (1 - \mathbb{I}[\text{done}]) \cdot \gamma \cdot V_{t-1}(s')\Big)$$
      $$V_t(s) = \max_{a \in \text{ACTIONS}} Q_t(s, a), \qquad \pi_t^*(s) = \arg\max_{a \in \text{ACTIONS}} Q_t(s, a)$$
  - Hệ số chiết khấu mặc định $\gamma = 0.99$ giúp ưu tiên hoàn thành sớm ở đầu ván (đồng bộ với `mdp.py`), trong khi biến $t$ giúp tự động điều chỉnh chiến lược khi `steps_remaining` giảm về cuối ván.

---

## 3. Cấu trúc triển khai trong `finite_mdp.py`

- `Agent.__init__(self, gamma=0.99)` (dòng 28–31): Khởi tạo hệ số `gamma`, bảng `policy` theo từng bước $t$, và `horizon = 100`.
- `Agent.reset(self, obs)` (dòng 33–50): Đọc bản đồ, vị trí `pickup`/`goal`, `slip_probability`, `steps_remaining`, và các mức thưởng từ `obs['rewards']`, sau đó gọi `_solve_finite_horizon()`.
- `Agent.act(self, obs)` (dòng 52–58): Tra cứu hành động trong $O(1)$ theo `(r, c, carrying)` tại tầng thời gian `t = steps_remaining` (kẹp trong khoảng `[1, self.horizon]`).
- `Agent._transitions(self, state, action)` (dòng 66–109): Sinh các nhánh chuyển trạng thái và phần thưởng theo đúng luật môi trường.
- `Agent._solve_finite_horizon(self)` (dòng 111–155): Precompute bảng `transitions` một lần trước vòng lặp, rồi chạy đúng `horizon` lượt quét ngược để điền `self.policy[t]`.

---

## 4. Kết quả thực nghiệm (9 bản đồ × 10 seeds = 90 episodes/mức)

So sánh trực tiếp với `mdp.py` (Infinite-Horizon Value Iteration):

| `slip_probability` | Agent | Success Rate | Mean Reward | Mean Steps |
| :---: | :--- | :---: | :---: | :---: |
| **0.1** | `mdp.py` | 100.00% | 11.8200 | 34.58 |
| **0.1** | `finite_mdp.py` | **100.00%** | **11.8200** | **34.58** |
| **0.2** | `mdp.py` | 100.00% | 10.0070 | 40.60 |
| **0.2** | `finite_mdp.py` | **100.00%** | **10.0070** | **40.60** |
| **0.3** | `mdp.py` | 88.89% | 6.7060 | 48.87 |
| **0.3** | `finite_mdp.py` | **90.00%** | **6.7290** | **48.38** |

---

## 5. Đánh giá ưu và nhược điểm

- **Ưu điểm:**
  - Không cần điều kiện dừng hội tụ (`theta`, `max_iterations`), luôn chạy cố định đúng `horizon` lượt quét.
  - Ở `slip = 0.1` và `0.2`, đạt kết quả bằng chính xác `mdp.py`.
  - Ở `slip = 0.3`, cải thiện cả tỷ lệ thành công (`+1.11%`), điểm trung bình (`+0.023`), và số bước trung bình (`-0.49` bước) nhờ tận dụng thông tin `steps_remaining`.
- **Hạn chế:**
  - Tốn bộ nhớ lưu `self.policy[1..horizon]` lớn hơn gấp $H$ lần so với `mdp.py` (tuy nhiên với lưới $\le 40 \times 40$ và $H = 100$ vẫn hoàn toàn nhẹ).
  - Nếu `horizon` rất lớn (ví dụ hàng nghìn bước) trên bản đồ nhỏ, `mdp.py` sẽ hội tụ và dừng sớm hơn.
