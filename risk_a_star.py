"""SMART WAREHOUSE AI CHALLENGE — RISK-AWARE A* AGENT"""

import heapq

ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')

ACTION_DELTAS = {
    'UP': (-1, 0),
    'RIGHT': (0, 1),
    'DOWN': (1, 0),
    'LEFT': (0, -1),
}

# Hai hướng trượt vuông góc tương ứng với mỗi hành động
PERPENDICULAR_ACTIONS = {
    'UP': ('LEFT', 'RIGHT'),
    'DOWN': ('LEFT', 'RIGHT'),
    'LEFT': ('UP', 'DOWN'),
    'RIGHT': ('UP', 'DOWN'),
}


class Agent:
    """Agent sử dụng Risk-aware A* để né tường và hành lang hẹp khi có xác suất trượt."""

    def __init__(self, risk_weight=6.0):
        # Với slip=0.2, 1 bên có tường -> p_wall=0.1 -> cộng thêm 0.6 vào chi phí bước đi
        self.risk_weight = risk_weight
        self.grid = None

    def reset(self, obs):
        """Khởi tạo lại agent cho mỗi episode mới."""
        self.grid = obs['grid']

    def act(self, obs):
        """Chọn hành động tối ưu rủi ro dựa trên trạng thái hiện tại."""
        grid = obs['grid']
        start = tuple(obs['position'])
        target = tuple(obs['goal']) if obs['carrying'] else tuple(obs['pickup'])
        slip_prob = obs.get('slip_probability', 0.2)

        if start == target:
            return 'UP'

        return self._risk_aware_astar(grid, start, target, slip_prob)

    def _manhattan(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _is_blocked(self, grid, r, c):
        rows, cols = len(grid), len(grid[0])
        return not (0 <= r < rows and 0 <= c < cols) or grid[r][c] == '#'

    def _step_cost(self, grid, pos, action, slip_prob):
        """Tính chi phí kỳ vọng cho 1 bước đi: 1.0 + phạt rủi ro trượt vào tường."""
        r, c = pos
        blocked_sides = 0

        for perp_action in PERPENDICULAR_ACTIONS[action]:
            dr, dc = ACTION_DELTAS[perp_action]
            if self._is_blocked(grid, r + dr, c + dc):
                blocked_sides += 1

        # Xác suất trượt vào vật cản/biên ở bước này
        p_wall = (slip_prob / 2.0) * blocked_sides
        return 1.0 + self.risk_weight * p_wall

    def _risk_aware_astar(self, grid, start, target, slip_prob):
        open_set = [(self._manhattan(start, target), 0.0, start)]
        g_score = {start: 0.0}
        came_from = {}

        while open_set:
            _, g, current = heapq.heappop(open_set)

            if g > g_score.get(current, float('inf')):
                continue

            if current == target:
                node = current
                while came_from[node][0] != start:
                    node = came_from[node][0]
                return came_from[node][1]

            r, c = current
            for action in ACTIONS:
                dr, dc = ACTION_DELTAS[action]
                nr, nc = r + dr, c + dc

                if not self._is_blocked(grid, nr, nc):
                    nxt = (nr, nc)
                    cost = self._step_cost(grid, current, action, slip_prob)
                    tentative_g = g + cost

                    if tentative_g < g_score.get(nxt, float('inf')):
                        g_score[nxt] = tentative_g
                        came_from[nxt] = (current, action)
                        f = tentative_g + self._manhattan(nxt, target)
                        heapq.heappush(open_set, (f, tentative_g, nxt))

        return 'UP'