"""SMART WAREHOUSE AI CHALLENGE — BFS (BREADTH-FIRST SEARCH) AGENT"""

from collections import deque

ACTIONS = ('UP', 'RIGHT', 'DOWN', 'LEFT')

ACTION_DELTAS = {
    'UP': (-1, 0),
    'RIGHT': (0, 1),
    'DOWN': (1, 0),
    'LEFT': (0, -1),
}


class Agent:
    """Agent sử dụng thuật toán tìm kiếm theo chiều rộng (BFS)."""

    def __init__(self):
        self.grid = None

    def reset(self, obs):
        """Khởi tạo lại agent cho mỗi episode mới."""
        self.grid = obs['grid']

    def act(self, obs):
        """Chọn bước đi đầu tiên trên đường đi ngắn nhất bằng BFS."""
        grid = obs['grid']
        start = tuple(obs['position'])
        target = tuple(obs['goal']) if obs['carrying'] else tuple(obs['pickup'])

        if start == target:
            return 'UP'

        return self._bfs_first_action(grid, start, target)

    def _bfs_first_action(self, grid, start, target):
        rows = len(grid)
        cols = len(grid[0])

        queue = deque([start])
        visited = {start}
        came_from = {}

        while queue:
            current = queue.popleft()
            if current == target:
                node = current
                while came_from[node][0] != start:
                    node = came_from[node][0]
                return came_from[node][1]

            r, c = current
            for action in ACTIONS:
                dr, dc = ACTION_DELTAS[action]
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] != '#':
                    nxt = (nr, nc)
                    if nxt not in visited:
                        visited.add(nxt)
                        came_from[nxt] = (current, action)
                        queue.append(nxt)

        return 'UP'
