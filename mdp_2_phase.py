"""SMART WAREHOUSE AI CHALLENGE — 2-PHASE MDP (VALUE ITERATION) AGENT"""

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
    """Agent giải MDP theo 2 giai đoạn riêng biệt:
    1. Chặng giao hàng (carrying = True): lan truyền ngược từ Goal.
    2. Chặng lấy hàng (carrying = False): lan truyền ngược từ Pickup.
    """

    def __init__(self, gamma=0.99, theta=1e-6, max_iterations=500):
        self.gamma = gamma
        self.theta = theta
        self.max_iterations = max_iterations
        self.policy_pickup = {}
        self.policy_deliver = {}

    def reset(self, obs):
        """Chạy 2 lần Value Iteration khi bắt đầu mỗi episode."""
        self.grid = obs['grid']
        self.rows = len(self.grid)
        self.cols = len(self.grid[0])
        self.pickup = tuple(obs['pickup'])
        self.goal = tuple(obs['goal'])
        self.slip_prob = obs.get('slip_probability', 0.2)

        # Các mức thưởng chuẩn của môi trường
        self.r_step = -0.10
        self.r_bump = -0.50
        self.r_pickup = 2.00
        self.r_goal = 10.00
        self.r_shaping = 0.15

        # Danh sách các ô hợp lệ (không phải vật cản '#')
        valid_cells = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if self.grid[r][c] != '#'
        ]

        # LẦN 1: Giải MDP cho chặng giao hàng (carrying = True -> đi tới Goal)
        V_deliver, self.policy_deliver = self._solve_deliver_phase(valid_cells)

        # LẦN 2: Giải MDP cho chặng lấy hàng (carrying = False -> đi tới Pickup)
        # Truyền giá trị V_deliver[self.pickup] vào để nối liền 2 chặng
        _, self.policy_pickup = self._solve_pickup_phase(
            valid_cells, V_deliver[self.pickup]
        )

    def act(self, obs):
        """Tra cứu hành động tối ưu theo giai đoạn hiện tại."""
        pos = tuple(obs['position'])
        if obs['carrying']:
            return self.policy_deliver.get(pos, 'UP')
        return self.policy_pickup.get(pos, 'UP')

    def _manhattan(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _is_blocked(self, r, c):
        return not (0 <= r < self.rows and 0 <= c < self.cols) or self.grid[r][c] == '#'

    def _outcomes(self, action):
        """Trả về các hướng di chuyển thực tế kèm xác suất."""
        res = [(1.0 - self.slip_prob, action)]
        slip_each = self.slip_prob / 2.0
        if slip_each > 0:
            for perp in PERPENDICULAR_ACTIONS[action]:
                res.append((slip_each, perp))
        return res

    # ==========================================================
    # LẦN 1: MDP CHẶNG GIAO HÀNG (carrying = True, đích = Goal)
    # ==========================================================
    def _solve_deliver_phase(self, cells):
        V = {cell: 0.0 for cell in cells}

        for _ in range(self.max_iterations):
            delta = 0.0
            new_V = {}
            for pos in cells:
                if pos == self.goal:
                    new_V[pos] = 0.0
                    continue

                best_q = max(self._q_deliver(pos, a, V) for a in ACTIONS)
                new_V[pos] = best_q
                delta = max(delta, abs(best_q - V[pos]))

            V = new_V
            if delta < self.theta:
                break

        policy = {
            pos: max(ACTIONS, key=lambda a: self._q_deliver(pos, a, V))
            for pos in cells
        }
        return V, policy

    def _q_deliver(self, pos, action, V):
        r, c = pos
        old_dist = self._manhattan(pos, self.goal)
        q_val = 0.0

        for prob, act in self._outcomes(action):
            dr, dc = ACTION_DELTAS[act]
            nr, nc = r + dr, c + dc

            if self._is_blocked(nr, nc):
                nxt = pos
                bumped = True
            else:
                nxt = (nr, nc)
                bumped = False

            delivered = (nxt == self.goal)

            reward = self.r_step
            if bumped:
                reward += self.r_bump
            if delivered:
                reward += self.r_goal

            new_dist = self._manhattan(nxt, self.goal)
            reward += (old_dist - new_dist) * self.r_shaping

            future = 0.0 if delivered else self.gamma * V[nxt]
            q_val += prob * (reward + future)

        return q_val

    # ==========================================================
    # LẦN 2: MDP CHẶNG LẤY HÀNG (carrying = False, đích = Pickup)
    # ==========================================================
    def _solve_pickup_phase(self, cells, pickup_continuation_value):
        V = {cell: 0.0 for cell in cells}

        for _ in range(self.max_iterations):
            delta = 0.0
            new_V = {}
            for pos in cells:
                best_q = max(
                    self._q_pickup(pos, a, V, pickup_continuation_value)
                    for a in ACTIONS
                )
                new_V[pos] = best_q
                delta = max(delta, abs(best_q - V[pos]))

            V = new_V
            if delta < self.theta:
                break

        policy = {
            pos: max(
                ACTIONS,
                key=lambda a: self._q_pickup(pos, a, V, pickup_continuation_value),
            )
            for pos in cells
        }
        return V, policy

    def _q_pickup(self, pos, action, V, pickup_continuation_value):
        r, c = pos
        old_dist = self._manhattan(pos, self.pickup)
        q_val = 0.0

        for prob, act in self._outcomes(action):
            dr, dc = ACTION_DELTAS[act]
            nr, nc = r + dr, c + dc

            if self._is_blocked(nr, nc):
                nxt = pos
                bumped = True
            else:
                nxt = (nr, nc)
                bumped = False

            picked_up = (nxt == self.pickup)

            reward = self.r_step
            if bumped:
                reward += self.r_bump
            if picked_up:
                reward += self.r_pickup
            else:
                # Chỉ áp dụng thưởng/phạt khoảng cách khi chưa chuyển pha nhặt hàng
                new_dist = self._manhattan(nxt, self.pickup)
                reward += (old_dist - new_dist) * self.r_shaping

            # Nếu bước này nhặt được hàng -> nối tiếp giá trị của chặng giao hàng
            future_v = pickup_continuation_value if picked_up else V[nxt]
            q_val += prob * (reward + self.gamma * future_v)

        return q_val