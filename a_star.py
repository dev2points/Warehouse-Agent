"""SMART WAREHOUSE AI CHALLENGE — BASELINE A* AGENT"""

import heapq

ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')

# Độ lệch (delta_row, delta_col) tương ứng với từng hành động
ACTION_DELTAS = {
    'UP': (-1, 0),
    'RIGHT': (0, 1),
    'DOWN': (1, 0),
    'LEFT': (0, -1),
}


class Agent:
    """Baseline Agent sử dụng thuật toán A* với heuristic Manhattan."""

    def __init__(self):
        self.grid = None

    def reset(self, obs):
        """Khởi tạo lại agent cho mỗi episode mới."""
        self.grid = obs['grid']

    def act(self, obs):
        """Chọn hành động tiếp theo dựa trên trạng thái hiện tại."""
        grid = obs['grid']
        start = tuple(obs['position'])
        # Chưa có hàng -> đi tới Pickup (P); đã có hàng -> đi tới Goal (G)
        target = tuple(obs['goal']) if obs['carrying'] else tuple(obs['pickup'])

        if start == target:
            return 'UP'

        return self._astar_first_action(grid, start, target)

    def _manhattan(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _astar_first_action(self, grid, start, target):
        rows = len(grid)
        cols = len(grid[0])

        # Hàng đợi ưu tiên lưu (f_score, g_score, (row, col))
        open_set = [(self._manhattan(start, target), 0, start)]
        g_score = {start: 0}
        # Lưu vết: node -> (parent_node, action_used)
        came_from = {}

        while open_set:
            _, g, current = heapq.heappop(open_set)

            # Bỏ qua bản ghi cũ trong heap nếu đã có đường ngắn hơn tới current
            if g > g_score.get(current, float('inf')):
                continue

            # Đã tới đích -> truy ngược về bước đi đầu tiên từ start
            if current == target:
                node = current
                while came_from[node][0] != start:
                    node = came_from[node][0]
                return came_from[node][1]

            r, c = current
            for action in ACTIONS:
                dr, dc = ACTION_DELTAS[action]
                nr, nc = r + dr, c + dc

                # Kiểm tra biên bản đồ và vật cản '#'
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != '#':
                    nxt = (nr, nc)
                    tentative_g = g + 1
                    if tentative_g < g_score.get(nxt, float('inf')):
                        g_score[nxt] = tentative_g
                        came_from[nxt] = (current, action)
                        f = tentative_g + self._manhattan(nxt, target)
                        heapq.heappush(open_set, (f, tentative_g, nxt))

        # Dự phòng nếu không tìm thấy đường đi
        return 'UP'