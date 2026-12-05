"""SMART WAREHOUSE AI CHALLENGE — MDP (VALUE ITERATION) AGENT"""

ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')

ACTION_DELTAS = {
    'UP': (-1, 0),
    'RIGHT': (0, 1),
    'DOWN': (1, 0),
    'LEFT': (0, -1),
}

PERPENDICULAR_ACTIONS = {
    'UP': ('LEFT', 'RIGHT'),
    'DOWN': ('LEFT', 'RIGHT'),
    'LEFT': ('UP', 'DOWN'),
    'RIGHT': ('UP', 'DOWN'),
}


class Agent:
    """Agent giải trực tiếp bài toán MDP bằng thuật toán Value Iteration."""

    def __init__(self, gamma=0.99, theta=1e-6, max_iterations=500):
        self.gamma = gamma
        self.theta = theta
        self.max_iterations = max_iterations
        self.policy = {}

    def reset(self, obs):
        """Tính toán chính sách tối ưu 1 lần duy nhất khi bắt đầu episode."""
        self.grid = obs['grid']
        self.rows = len(self.grid)
        self.cols = len(self.grid[0])
        self.pickup = tuple(obs['pickup'])
        self.goal = tuple(obs['goal'])
        self.slip_prob = obs.get('slip_probability', 0.2)

        # Lấy tham số thưởng mặc định theo mô hình MDP của môi trường
        self.r_step = -0.10
        self.r_bump = -0.50
        self.r_pickup = 2.00
        self.r_goal = 10.00
        self.r_shaping = 0.15

        self._solve_value_iteration()

    def act(self, obs):
        """Tra cứu hành động tối ưu trong O(1) từ chính sách đã tính."""
        r, c = obs['position']
        carrying = bool(obs['carrying'])
        return self.policy.get((r, c, carrying), 'UP')

    def _manhattan(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _is_blocked(self, r, c):
        return not (0 <= r < self.rows and 0 <= c < self.cols) or self.grid[r][c] == '#'

    def _transitions(self, state, action):
        """Trả về danh sách (prob, next_state, reward, done) cho (state, action)."""
        r, c, carrying = state
        intended_prob = 1.0 - self.slip_prob
        slip_each = self.slip_prob / 2.0

        outcomes = [(intended_prob, action)]
        for perp in PERPENDICULAR_ACTIONS[action]:
            if slip_each > 0:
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

            # Xác định trạng thái mang hàng và kết thúc
            picked_up = (not carrying) and ((nr, nc) == self.pickup)
            next_carrying = True if picked_up else carrying
            delivered = carrying and ((nr, nc) == self.goal)

            # Tính hàm thưởng đúng theo luật môi trường
            reward = self.r_step
            if bumped:
                reward += self.r_bump
            if picked_up:
                reward += self.r_pickup
            if delivered:
                reward += self.r_goal

            # Thưởng khoảng cách chỉ áp dụng khi không có chuyển giai đoạn nhặt hàng
            if not picked_up:
                new_dist = self._manhattan((nr, nc), current_target)
                reward += (old_dist - new_dist) * self.r_shaping

            results.append((prob, (nr, nc, next_carrying), reward, delivered))

        return results

    def _solve_value_iteration(self):
        """Chạy Value Iteration cho toàn bộ không gian trạng thái (r, c, carrying)."""
        # Khởi tạo tập trạng thái hợp lệ (không phải vật cản '#')
        states = [
            (r, c, carrying)
            for r in range(self.rows)
            for c in range(self.cols)
            if self.grid[r][c] != '#'
            for carrying in (False, True)
        ]

        V = {s: 0.0 for s in states}

        # Lặp cập nhật phương trình Bellman tối ưu
        for _ in range(self.max_iterations):
            delta = 0.0
            new_V = {}

            for s in states:
                r, c, carrying = s
                # Trạng thái kết thúc: đã mang hàng tới Goal
                if carrying and (r, c) == self.goal:
                    new_V[s] = 0.0
                    continue

                best_q = float('-inf')
                for action in ACTIONS:
                    q_val = 0.0
                    for prob, nxt, reward, done in self._transitions(s, action):
                        future = 0.0 if done else self.gamma * V[nxt]
                        q_val += prob * (reward + future)
                    if q_val > best_q:
                        best_q = q_val

                new_V[s] = best_q
                delta = max(delta, abs(best_q - V[s]))

            V = new_V
            if delta < self.theta:
                break

        # Trích xuất chính sách tối ưu pi*(s)
        self.policy = {}
        for s in states:
            best_action = ACTIONS[0]
            best_q = float('-inf')
            for action in ACTIONS:
                q_val = 0.0
                for prob, nxt, reward, done in self._transitions(s, action):
                    future = 0.0 if done else self.gamma * V[nxt]
                    q_val += prob * (reward + future)
                if q_val > best_q:
                    best_q = q_val
                    best_action = action
            self.policy[s] = best_action