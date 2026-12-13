"""SMART WAREHOUSE AI CHALLENGE — RISK-AWARE MDP (VALUE ITERATION) AGENT"""

import math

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
    """Risk-aware MDP Agent sử dụng Value Iteration kết hợp né rủi ro va chạm.

    Ý tưởng:
    1. Trong quá trình lập kế hoạch (Value Iteration), có thể tăng nhẹ trọng số
       phạt va chạm tường (collision_risk_scale) để agent ưu tiên đi ở làn thoáng
       thay vì bám sát tường khi khoảng cách tương đương.
    2. Khi chọn hành động tối ưu, đánh giá theo tiêu chí Mean - lambda * Std
       (risk-averse) để ưu tiên hướng có độ ổn định cao, hạn chế bị phạt nặng
       khi xảy ra trượt (slip).
    """

    def __init__(
        self,
        gamma=0.99,
        theta=1e-6,
        max_iterations=500,
        risk_aversion=0.02,
        collision_risk_scale=1.0,
    ):
        self.gamma = gamma
        self.theta = theta
        self.max_iterations = max_iterations
        self.risk_aversion = risk_aversion
        self.collision_risk_scale = collision_risk_scale
        self.policy = {}

    def reset(self, obs):
        """Tính toán chính sách tối ưu 1 lần duy nhất khi bắt đầu episode."""
        self.grid = obs['grid']
        self.rows = len(self.grid)
        self.cols = len(self.grid[0])
        self.pickup = tuple(obs['pickup'])
        self.goal = tuple(obs['goal'])
        self.slip_prob = obs.get('slip_probability', 0.2)

        rewards = obs.get('rewards', {})
        self.r_step = rewards.get('step', -0.10)
        self.r_bump = rewards.get('collision', -0.50) * self.collision_risk_scale
        self.r_pickup = rewards.get('pickup', 2.00)
        self.r_goal = rewards.get('delivery', 10.00)
        self.r_shaping = rewards.get('shaping_weight', 0.15)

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
        if slip_each > 0:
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
            delivered = carrying and ((nr, nc) == self.goal)

            reward = self.r_step
            if bumped:
                reward += self.r_bump
            if picked_up:
                reward += self.r_pickup
            if delivered:
                reward += self.r_goal

            if not picked_up:
                new_dist = self._manhattan((nr, nc), current_target)
                reward += (old_dist - new_dist) * self.r_shaping

            results.append((prob, (nr, nc, next_carrying), reward, delivered))

        return results

    def _action_score(self, transitions_sa, V):
        """Tính điểm hành động theo Mean - risk_aversion * Std."""
        returns = []
        mean = 0.0
        for prob, nxt, reward, done in transitions_sa:
            future = 0.0 if done else self.gamma * V[nxt]
            val = reward + future
            returns.append((prob, val))
            mean += prob * val

        if self.risk_aversion <= 0.0:
            return mean

        variance = sum(prob * (val - mean) ** 2 for prob, val in returns)
        return mean - self.risk_aversion * math.sqrt(variance)

    def _solve_value_iteration(self):
        """Chạy Value Iteration cho toàn bộ không gian trạng thái (r, c, carrying)."""
        states = [
            (r, c, carrying)
            for r in range(self.rows)
            for c in range(self.cols)
            if self.grid[r][c] != '#'
            for carrying in (False, True)
        ]

        transitions = {
            s: [self._transitions(s, a) for a in ACTIONS]
            for s in states
        }

        V = {s: 0.0 for s in states}

        for _ in range(self.max_iterations):
            delta = 0.0

            for s in states:
                r, c, carrying = s
                if carrying and (r, c) == self.goal:
                    continue

                best_score = max(self._action_score(t_sa, V) for t_sa in transitions[s])
                delta = max(delta, abs(best_score - V[s]))
                V[s] = best_score

            if delta < self.theta:
                break

        self.policy = {
            s: max(
                zip(ACTIONS, transitions[s]),
                key=lambda item: self._action_score(item[1], V),
            )[0]
            for s in states
        }
