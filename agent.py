"""SMART WAREHOUSE AI CHALLENGE — OPTIMIZED EXACT FINITE-HORIZON MDP AGENT

Phiên bản đóng gói chính thức cho `agent.py`, tối ưu trực tiếp từ `finite_mdp.py`:
- Giải chính xác bài toán MDP hữu hạn bước (Exact Finite-Horizon Backward Induction)
  theo đúng `steps_remaining`, tự động ưu tiên đường nhanh khi gần hết giới hạn bước.
- Đọc động toàn bộ cấu hình từ `obs` (bản đồ, `pickup`, `goal`, `slip_probability`,
  `steps_remaining`, bảng thưởng `rewards`) — không hard-code bản đồ hay seed.
- Tối ưu hiệu năng cao bằng thư viện chuẩn Python:
  1. Đánh chỉ số trạng thái dạng số nguyên phẳng (`flat list indexing`) thay cho `dict`.
  2. Tiền tính toán phần thưởng kỳ vọng R(s, a), gom các nhánh chuyển trạng thái trùng,
     nhân sẵn hệ số chiết khấu và cố định cấu trúc nhánh để loại bỏ vòng lặp con.
  3. Lưu chính sách theo tầng thời gian bằng `bytearray` (tiết kiệm ~8x bộ nhớ).
- Cơ chế fallback 3 tầng an toàn cho bản đồ ẩn cực lớn:
  Finite-Horizon DP -> Gauss-Seidel Value Iteration -> Risk-Aware A*.

Giao diện bắt buộc:
    agent = Agent()
    agent.reset(obs)
    action = agent.act(obs)  # Trả về một trong: 'UP', 'RIGHT', 'DOWN', 'LEFT'
"""

import heapq

ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')
ACTION_DELTAS = (
    (-1, 0),  # 0: UP
    (0, 1),   # 1: RIGHT
    (1, 0),   # 2: DOWN
    (0, -1),  # 3: LEFT
)
# Hai hướng trượt vuông góc (chỉ số trong ACTIONS) ứng với mỗi hành động
LEFT_OF_IDX = (3, 0, 1, 2)   # UP->LEFT, RIGHT->UP, DOWN->RIGHT, LEFT->DOWN
RIGHT_OF_IDX = (1, 2, 3, 0)  # UP->RIGHT, RIGHT->DOWN, DOWN->LEFT, LEFT->UP

# Ngưỡng bảo vệ tài nguyên (bao phủ tốt tới bản đồ 40x40 với H = 100)
MAX_FH_STATE_STEPS = 450_000
MAX_VI_STATES = 20_000


class Agent:
    """Tác tử AI dùng Finite-Horizon MDP tối ưu tốc độ & bộ nhớ (fallback an toàn)."""

    def __init__(self, gamma=1.0, vi_gamma=0.995, vi_theta=1e-6, vi_max_iter=500):
        self.gamma = gamma
        self.vi_gamma = vi_gamma
        self.vi_theta = vi_theta
        self.vi_max_iter = vi_max_iter

        self.grid = None
        self.rows = 0
        self.cols = 0
        self.pickup = None
        self.goal = None
        self.slip_prob = 0.20
        self.horizon = 100

        self.state_to_idx = {}
        self.mode = 'finite_horizon'  # 'finite_horizon' | 'value_iteration' | 'risk_astar'
        self.fh_policy = None         # list[bytearray]: fh_policy[rem][s_idx] -> action_idx
        self.vi_policy = None         # bytearray: vi_policy[s_idx] -> action_idx

    def reset(self, obs):
        """Đọc cấu hình episode từ obs và lập kế hoạch chính sách tối ưu."""
        self.grid = tuple(obs['grid'])
        self.rows = len(self.grid)
        self.cols = len(self.grid[0])
        self.pickup = tuple(obs['pickup'])
        self.goal = tuple(obs['goal'])
        self.slip_prob = float(obs.get('slip_probability', 0.20))
        self.horizon = max(1, int(obs.get('steps_remaining', 100)))

        # Đọc động bảng thưởng từ observation (khớp hoàn toàn core/environment.py)
        rewards = obs.get('rewards') or {}
        self.r_step = float(rewards.get('step', -0.10))
        self.r_collision = float(rewards.get('collision', -0.50))
        self.r_pickup = float(rewards.get('pickup', 2.00))
        self.r_delivery = float(rewards.get('delivery', 10.00))
        self.r_shaping = float(rewards.get('shaping_weight', 0.15))

        # Đánh chỉ số nguyên phẳng cho toàn bộ trạng thái hợp lệ (r, c, cargo)
        state_to_idx = {}
        states = []
        for r in range(self.rows):
            row_str = self.grid[r]
            for c in range(self.cols):
                if row_str[c] != '#':
                    base = len(states)
                    state_to_idx[(r, c, 0)] = base
                    state_to_idx[(r, c, 1)] = base + 1
                    states.append((r, c, 0))
                    states.append((r, c, 1))

        self.state_to_idx = state_to_idx
        num_states = len(states)
        self.fh_policy = None
        self.vi_policy = None

        if num_states == 0:
            self.mode = 'risk_astar'
            return

        # Chọn tầng giải phù hợp theo quy mô không gian trạng thái & chân trời
        if num_states * self.horizon <= MAX_FH_STATE_STEPS:
            self.mode = 'finite_horizon'
            packed = self._build_packed_transitions(states, self.gamma)
            self._solve_finite_horizon(num_states, packed)
        elif num_states <= MAX_VI_STATES:
            self.mode = 'value_iteration'
            packed = self._build_packed_transitions(states, self.vi_gamma)
            self._solve_value_iteration(num_states, packed)
        else:
            self.mode = 'risk_astar'

    def act(self, obs):
        """Tra cứu hành động tối ưu trong O(1) theo trạng thái & bước còn lại."""
        r, c = obs['position']
        cargo = 1 if obs['carrying'] else 0
        s_idx = self.state_to_idx.get((r, c, cargo))

        if s_idx is not None:
            if self.mode == 'finite_horizon' and self.fh_policy is not None:
                rem = int(obs.get('steps_remaining', 1))
                if rem < 1:
                    rem = 1
                elif rem > self.horizon:
                    rem = self.horizon
                return ACTIONS[self.fh_policy[rem][s_idx]]

            if self.mode == 'value_iteration' and self.vi_policy is not None:
                return ACTIONS[self.vi_policy[s_idx]]

        # Fallback khi bản đồ quá lớn hoặc trạng thái ngoài bảng
        target = self.goal if cargo else self.pickup
        return self._risk_aware_astar((r, c), target)

    def _build_packed_transitions(self, states, gamma):
        """Tiền tính toán bảng chuyển trạng thái gom nhánh & cố định 3 khe (fixed-arity).

        Sử dụng chỉ số ảo `term_idx = len(states)` có giá trị V[term_idx] = 0.0 luôn cố định
        để gom mọi nhánh kết thúc / nhánh trống về cùng định dạng 4 hành động phẳng,
        giúp vòng lặp Bellman không cần vòng lặp con hay rẽ nhánh kiểm tra `done`.
        """
        num_states = len(states)
        term_idx = num_states  # Khe ảo luôn mang V = 0.0
        rows, cols = self.rows, self.cols
        grid = self.grid
        pickup = self.pickup
        goal = self.goal
        p_slip = self.slip_prob
        p_main = 1.0 - p_slip
        p_side = p_slip * 0.5

        r_step = self.r_step
        r_coll = self.r_collision
        r_pick = self.r_pickup
        r_deliv = self.r_delivery
        r_shape = self.r_shaping
        state_to_idx = self.state_to_idx

        packed = []
        for s_idx, (r, c, cargo) in enumerate(states):
            if cargo and (r, c) == goal:
                continue

            target = goal if cargo else pickup
            before_dist = abs(r - target[0]) + abs(c - target[1])
            act_data = []

            for a_idx in range(4):
                if p_side > 0.0:
                    branches = (
                        (a_idx, p_main),
                        (LEFT_OF_IDX[a_idx], p_side),
                        (RIGHT_OF_IDX[a_idx], p_side),
                    )
                else:
                    branches = ((a_idx, 1.0),)

                exp_reward = 0.0
                merged = {}

                for d_idx, prob in branches:
                    if prob <= 0.0:
                        continue
                    dr, dc = ACTION_DELTAS[d_idx]
                    nr, nc = r + dr, c + dc
                    hit_wall = (
                        nr < 0 or nr >= rows or nc < 0 or nc >= cols
                        or grid[nr][nc] == '#'
                    )
                    if hit_wall:
                        nr, nc = r, c

                    new_cargo = 1 if (cargo or (nr, nc) == pickup) else 0
                    is_term = bool(new_cargo and (nr, nc) == goal)

                    reward = r_step
                    if hit_wall:
                        reward += r_coll
                    if (not cargo) and new_cargo:
                        reward += r_pick
                    if is_term:
                        reward += r_deliv
                    if new_cargo == cargo:
                        after_dist = abs(nr - target[0]) + abs(nc - target[1])
                        reward += r_shape * (before_dist - after_dist)

                    exp_reward += prob * reward
                    if not is_term:
                        nxt_idx = state_to_idx[(nr, nc, new_cargo)]
                        merged[nxt_idx] = merged.get(nxt_idx, 0.0) + prob

                # Đóng gói cố định 3 cặp (gamma * prob, nxt_idx)
                items = list(merged.items())
                n_items = len(items)
                if n_items == 0:
                    act_data.append((exp_reward, 0.0, term_idx, 0.0, term_idx, 0.0, term_idx))
                elif n_items == 1:
                    n0, p0 = items[0]
                    act_data.append((exp_reward, gamma * p0, n0, 0.0, term_idx, 0.0, term_idx))
                elif n_items == 2:
                    (n0, p0), (n1, p1) = items
                    act_data.append((exp_reward, gamma * p0, n0, gamma * p1, n1, 0.0, term_idx))
                else:
                    (n0, p0), (n1, p1), (n2, p2) = items[:3]
                    act_data.append((exp_reward, gamma * p0, n0, gamma * p1, n1, gamma * p2, n2))

            packed.append((s_idx, act_data[0], act_data[1], act_data[2], act_data[3]))

        return tuple(packed)

    def _solve_finite_horizon(self, num_states, packed):
        """Quy hoạch động ngược tối ưu cho t = 1..horizon (không dùng dict trong vòng lặp)."""
        H = self.horizon
        # Phần tử cuối cùng (index = num_states) là khe ảo terminal luôn có giá trị 0.0
        V_prev = [0.0] * (num_states + 1)
        fh_policy = [None] * (H + 1)
        eps = 1e-12

        for rem in range(1, H + 1):
            V_curr = [0.0] * (num_states + 1)
            pi_curr = bytearray(num_states)
            Vp = V_prev  # Biến cục bộ tăng tốc truy cập trong vòng lặp

            for s_idx, a0, a1, a2, a3 in packed:
                q0 = a0[0] + a0[1] * Vp[a0[2]] + a0[3] * Vp[a0[4]] + a0[5] * Vp[a0[6]]
                best_q = q0
                best_a = 0

                q1 = a1[0] + a1[1] * Vp[a1[2]] + a1[3] * Vp[a1[4]] + a1[5] * Vp[a1[6]]
                if q1 > best_q + eps:
                    best_q = q1
                    best_a = 1

                q2 = a2[0] + a2[1] * Vp[a2[2]] + a2[3] * Vp[a2[4]] + a2[5] * Vp[a2[6]]
                if q2 > best_q + eps:
                    best_q = q2
                    best_a = 2

                q3 = a3[0] + a3[1] * Vp[a3[2]] + a3[3] * Vp[a3[4]] + a3[5] * Vp[a3[6]]
                if q3 > best_q + eps:
                    best_q = q3
                    best_a = 3

                V_curr[s_idx] = best_q
                pi_curr[s_idx] = best_a

            V_prev = V_curr
            fh_policy[rem] = pi_curr

        self.fh_policy = fh_policy

    def _solve_value_iteration(self, num_states, packed):
        """Tầng dự phòng 2: Gauss-Seidel Value Iteration cập nhật tại chỗ."""
        theta = self.vi_theta
        V = [0.0] * (num_states + 1)
        eps = 1e-12

        for _ in range(self.vi_max_iter):
            delta = 0.0
            for s_idx, a0, a1, a2, a3 in packed:
                q0 = a0[0] + a0[1] * V[a0[2]] + a0[3] * V[a0[4]] + a0[5] * V[a0[6]]
                q1 = a1[0] + a1[1] * V[a1[2]] + a1[3] * V[a1[4]] + a1[5] * V[a1[6]]
                q2 = a2[0] + a2[1] * V[a2[2]] + a2[3] * V[a2[4]] + a2[5] * V[a2[6]]
                q3 = a3[0] + a3[1] * V[a3[2]] + a3[3] * V[a3[4]] + a3[5] * V[a3[6]]
                best_q = q0
                if q1 > best_q:
                    best_q = q1
                if q2 > best_q:
                    best_q = q2
                if q3 > best_q:
                    best_q = q3
                diff = abs(best_q - V[s_idx])
                if diff > delta:
                    delta = diff
                V[s_idx] = best_q
            if delta < theta:
                break

        policy = bytearray(num_states)
        for s_idx, a0, a1, a2, a3 in packed:
            q0 = a0[0] + a0[1] * V[a0[2]] + a0[3] * V[a0[4]] + a0[5] * V[a0[6]]
            best_q = q0
            best_a = 0
            q1 = a1[0] + a1[1] * V[a1[2]] + a1[3] * V[a1[4]] + a1[5] * V[a1[6]]
            if q1 > best_q + eps:
                best_q = q1
                best_a = 1
            q2 = a2[0] + a2[1] * V[a2[2]] + a2[3] * V[a2[4]] + a2[5] * V[a2[6]]
            if q2 > best_q + eps:
                best_q = q2
                best_a = 2
            q3 = a3[0] + a3[1] * V[a3[2]] + a3[3] * V[a3[4]] + a3[5] * V[a3[6]]
            if q3 > best_q + eps:
                best_q = q3
                best_a = 3
            policy[s_idx] = best_a

        self.vi_policy = policy

    def _risk_aware_astar(self, start, target):
        """Tầng dự phòng 3: Risk-Aware A* cho các bản đồ ẩn siêu lớn."""
        if start == target:
            return 'UP'

        rows, cols = self.rows, self.cols
        grid = self.grid
        slip = self.slip_prob
        risk_weight = 6.0

        def is_blocked(r, c):
            return r < 0 or r >= rows or c < 0 or c >= cols or grid[r][c] == '#'

        def manhattan(a, b):
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        open_set = [(manhattan(start, target), 0.0, start)]
        g_score = {start: 0.0}
        came_from = {}

        while open_set:
            _, g, curr = heapq.heappop(open_set)
            if g > g_score.get(curr, float('inf')):
                continue
            if curr == target:
                node = curr
                while came_from[node][0] != start:
                    node = came_from[node][0]
                return came_from[node][1]

            r, c = curr
            for a_idx, action in enumerate(ACTIONS):
                dr, dc = ACTION_DELTAS[a_idx]
                nr, nc = r + dr, c + dc
                if is_blocked(nr, nc):
                    continue
                blocked_sides = 0
                for side_idx in (LEFT_OF_IDX[a_idx], RIGHT_OF_IDX[a_idx]):
                    sdr, sdc = ACTION_DELTAS[side_idx]
                    if is_blocked(r + sdr, c + sdc):
                        blocked_sides += 1
                cost = 1.0 + risk_weight * (slip * 0.5) * blocked_sides
                nxt = (nr, nc)
                tentative_g = g + cost
                if tentative_g < g_score.get(nxt, float('inf')):
                    g_score[nxt] = tentative_g
                    came_from[nxt] = (curr, action)
                    heapq.heappush(open_set, (tentative_g + manhattan(nxt, target), tentative_g, nxt))

        return 'UP'
