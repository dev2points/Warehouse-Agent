"""SMART WAREHOUSE AI CHALLENGE — FINITE-HORIZON MDP AGENT (DICT IMPLEMENTATION)

Giải pháp tác tử AI sử dụng Quy hoạch động hữu hạn bước (Exact Finite-Horizon MDP):
- Mô hình hóa chính xác không gian trạng thái s = (row, col, carrying) và hàm chuyển
  trạng thái ngẫu nhiên theo xác suất trượt `slip_probability`.
- Đọc động toàn bộ thông số từ observation `obs` (bản đồ, `pickup`, `goal`,
  `steps_remaining`, `slip_probability`, bảng thưởng `rewards`) — không hard-code
  bản đồ hay seed đánh giá.
- Khác với Infinite-Horizon Value Iteration (chính sách tĩnh chỉ phụ thuộc trạng thái s),
  Finite-Horizon DP tính chính sách phụ thuộc thời gian pi_t*(s) theo đúng số bước còn lại
  t = steps_remaining, giúp agent tự động điều chỉnh chiến lược khi gần hết giới hạn bước.

Giao diện bắt buộc:
    agent = Agent()
    agent.reset(obs)
    action = agent.act(obs)  # Trả về một trong: 'UP', 'RIGHT', 'DOWN', 'LEFT'
"""

ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')

# Độ lệch (delta_row, delta_col) ứng với từng hành động
ACTION_DELTAS = {
    'UP': (-1, 0),
    'RIGHT': (0, 1),
    'DOWN': (1, 0),
    'LEFT': (0, -1),
}

# Hai hướng trượt vuông góc (mỗi hướng xác suất slip_probability / 2)
PERPENDICULAR_ACTIONS = {
    'UP': ('LEFT', 'RIGHT'),
    'DOWN': ('LEFT', 'RIGHT'),
    'LEFT': ('UP', 'DOWN'),
    'RIGHT': ('UP', 'DOWN'),
}


class Agent:
    """Finite-Horizon MDP Agent dùng cấu trúc từ điển (dict) tối ưu tổng reward kỳ vọng.

    Tham số:
        gamma (float): Hệ số chiết khấu mặc định 0.999 — gần như khớp hoàn toàn tổng
            reward không chiết khấu của môi trường, đồng thời ưu tiên hoàn thành nhiệm vụ
            sớm hơn khi tồn tại nhiều đường đi có tổng reward bằng nhau.
    """

    def __init__(self, gamma=0.999):
        self.gamma = gamma
        self.grid = None
        self.rows = 0
        self.cols = 0
        self.pickup = None
        self.goal = None
        self.slip_prob = 0.20
        self.horizon = 100
        self.policy = {}

    def reset(self, obs):
        """Đọc thông số từ obs đầu episode và giải quy hoạch động ngược cho t = 1..horizon."""
        self.grid = obs['grid']
        self.rows = len(self.grid)
        self.cols = len(self.grid[0])
        self.pickup = tuple(obs['pickup'])
        self.goal = tuple(obs['goal'])
        self.slip_prob = float(obs.get('slip_probability', 0.20))
        self.horizon = max(1, int(obs.get('steps_remaining', 100)))

        # Đọc động bảng thưởng từ môi trường (phòng thủ khi obs['rewards'] là None)
        rewards = obs.get('rewards') or {}
        self.r_step = float(rewards.get('step', -0.10))
        self.r_bump = float(rewards.get('collision', -0.50))
        self.r_pickup = float(rewards.get('pickup', 2.00))
        self.r_goal = float(rewards.get('delivery', 10.00))
        self.r_shaping = float(rewards.get('shaping_weight', 0.15))

        self._solve_finite_horizon()

    def act(self, obs):
        """Tra cứu hành động tối ưu trong O(1) theo (r, c, carrying) và steps_remaining."""
        r, c = obs['position']
        carrying = bool(obs['carrying'])
        t = int(obs.get('steps_remaining', 1))
        t = max(1, min(t, self.horizon))
        return self.policy.get(t, {}).get((r, c, carrying), 'UP')

    def _manhattan(self, a, b):
        """Khoảng cách Manhattan giữa hai tọa độ (r, c)."""
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _is_blocked(self, r, c):
        """Kiểm tra tọa độ (r, c) có nằm ngoài biên bản đồ hoặc là vật cản '#' hay không."""
        return not (0 <= r < self.rows and 0 <= c < self.cols) or self.grid[r][c] == '#'

    def _transitions(self, state, action):
        """Sinh các nhánh chuyển trạng thái (prob, next_state, reward, done) cho (state, action).

        Mô phỏng chính xác quy tắc của core/environment.py:
        - Đi đúng hướng với xác suất (1 - slip_prob), trượt sang hai hướng vuông góc mỗi hướng slip_prob / 2.
        - Đâm vật cản/biên -> đứng nguyên tại chỗ và chịu thêm phạt collision.
        - Reward shaping theo khoảng cách Manhattan chỉ áp dụng khi không có chuyển giai đoạn nhặt hàng.
        """
        r, c, carrying = state
        intended_prob = 1.0 - self.slip_prob
        slip_each = self.slip_prob / 2.0

        outcomes = []
        if intended_prob > 0.0:
            outcomes.append((intended_prob, action))
        if slip_each > 0.0:
            for perp in PERPENDICULAR_ACTIONS[action]:
                outcomes.append((slip_each, perp))

        results = []
        current_target = self.goal if carrying else self.pickup
        old_dist = self._manhattan((r, c), current_target)

        for prob, act in outcomes:
            dr, dc = ACTION_DELTAS[act]
            nr, nc = r + dr, c + dc

            if self._is_blocked(nr, nc):
                nr, nc = r, c
                bumped = True
            else:
                bumped = False

            picked_up = (not carrying) and ((nr, nc) == self.pickup)
            next_carrying = True if picked_up else carrying
            delivered = next_carrying and ((nr, nc) == self.goal)

            reward = self.r_step
            if bumped:
                reward += self.r_bump
            if picked_up:
                reward += self.r_pickup
            if delivered:
                reward += self.r_goal

            # Chỉ cộng/trừ reward shaping khi không đổi giai đoạn (chưa nhặt hàng trong bước này)
            if not picked_up:
                new_dist = self._manhattan((nr, nc), current_target)
                reward += (old_dist - new_dist) * self.r_shaping

            results.append((prob, (nr, nc, next_carrying), reward, delivered))

        return results

    def _solve_finite_horizon(self):
        """Quy hoạch động ngược (Backward Induction) từ t = 1 tới t = horizon.

        Công thức Bellman hữu hạn bước với điều kiện biên V_0(s) = 0:
            Q_t(s, a) = sum_{(p, s', r, done)} p * [r + (0 nếu done ngược lại gamma * V_{t-1}(s'))]
            V_t(s)    = max_{a in ACTIONS} Q_t(s, a)
            pi_t*(s)  = argmax_{a in ACTIONS} Q_t(s, a)
        """
        states = [
            (r, c, carrying)
            for r in range(self.rows)
            for c in range(self.cols)
            if self.grid[r][c] != '#'
            for carrying in (False, True)
        ]

        # Tiền tính toán bảng chuyển trạng thái một lần cho mọi (s, a)
        transitions = {
            s: [self._transitions(s, a) for a in ACTIONS]
            for s in states
        }

        V_prev = {s: 0.0 for s in states}
        self.policy = {}

        for t in range(1, self.horizon + 1):
            V_curr = {}
            pi_t = {}

            for s in states:
                r, c, carrying = s
                if carrying and (r, c) == self.goal:
                    V_curr[s] = 0.0
                    pi_t[s] = ACTIONS[0]
                    continue

                best_q = float('-inf')
                best_a = ACTIONS[0]
                for action, t_sa in zip(ACTIONS, transitions[s]):
                    q_val = sum(
                        prob * (reward + (0.0 if done else self.gamma * V_prev[nxt]))
                        for prob, nxt, reward, done in t_sa
                    )
                    if q_val > best_q:
                        best_q = q_val
                        best_a = action

                V_curr[s] = best_q
                pi_t[s] = best_a

            V_prev = V_curr
            self.policy[t] = pi_t
