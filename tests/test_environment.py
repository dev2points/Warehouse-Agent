"""Kiểm thử engine môi trường Smart Warehouse (core/environment.py & core/runner.py)."""

import unittest
from pathlib import Path

from core.environment import ACTIONS, Config, MAPS, Warehouse, parse_grid
from core.runner import load_agent, run_episode

ROOT = Path(__file__).resolve().parents[1]


class TestEnvironment(unittest.TestCase):
    """Kiểm thử luật di chuyển, phần thưởng, xác suất trượt và tính tái lập của môi trường."""

    def test_builtin_maps_are_valid(self):
        # Kiểm tra tối thiểu 3 bản đồ chuẩn và toàn bộ bản đồ mở rộng đều hợp lệ
        for required_map in ('warehouse_a', 'warehouse_b', 'warehouse_c'):
            self.assertIn(required_map, MAPS)
        for name, grid in MAPS.items():
            s, p, g = parse_grid(grid)
            self.assertNotEqual(s, p, f'{name}: S và P không được trùng nhau')
            self.assertNotEqual(p, g, f'{name}: P và G không được trùng nhau')
            widths = {len(row) for row in grid}
            self.assertEqual(len(widths), 1, f'{name}: Bản đồ phải là hình chữ nhật')

    def test_deterministic_pickup_and_delivery_rewards(self):
        mini_grid = [
            'S.P',
            '..G',
        ]
        env = Warehouse(grid=mini_grid, seed=0, config=Config(slip_probability=0.0))
        obs = env.reset()
        self.assertEqual(obs['position'], [0, 0])
        self.assertFalse(obs['carrying'])

        # Bước 1: tiến gần P 1 ô => step (-0.10) + shaping (+0.15) = +0.05
        obs, r1, done, _ = env.step('RIGHT')
        self.assertEqual(obs['position'], [0, 1])
        self.assertAlmostEqual(r1, 0.05, places=6)
        self.assertFalse(done)

        # Bước 2: nhặt hàng tại P => step (-0.10) + pickup (+2.00), không áp dụng shaping = +1.90
        obs, r2, done, _ = env.step('RIGHT')
        self.assertTrue(obs['carrying'])
        self.assertAlmostEqual(r2, 1.90, places=6)
        self.assertFalse(done)

        # Bước 3: giao hàng tại G => step (-0.10) + delivery (+10.0) + shaping (+0.15) = +10.05
        obs, r3, done, info = env.step('DOWN')
        self.assertTrue(done)
        self.assertTrue(info['success'])
        self.assertAlmostEqual(r3, 10.05, places=6)

    def test_wall_collision_and_boundary_penalty(self):
        mini_grid = [
            'S#P',
            '..G',
        ]
        env = Warehouse(grid=mini_grid, seed=0, config=Config(slip_probability=0.0))
        env.reset()
        # Đâm vật cản '#'
        obs, r_wall, done, _ = env.step('RIGHT')
        self.assertEqual(obs['position'], [0, 0])
        self.assertAlmostEqual(r_wall, -0.60, places=6)
        self.assertFalse(done)
        # Đâm biên trên
        obs, r_edge, done, _ = env.step('UP')
        self.assertEqual(obs['position'], [0, 0])
        self.assertAlmostEqual(r_edge, -0.60, places=6)
        self.assertFalse(done)

    def test_timeout_when_max_steps_reached(self):
        mini_grid = [
            'S.P',
            '..G',
        ]
        env = Warehouse(grid=mini_grid, seed=0, config=Config(slip_probability=0.0, max_steps=2))
        env.reset()
        env.step('UP')
        _, _, done, info = env.step('UP')
        self.assertTrue(done)
        self.assertFalse(info['success'])
        self.assertTrue(info['timeout'])

    def test_stochastic_transition_probabilities_sum_to_one(self):
        env = Warehouse('warehouse_a', seed=0, config=Config(slip_probability=0.20))
        for state in env.all_states():
            for action in ACTIONS:
                outcomes = env.transition_outcomes(state, action)
                total_p = sum(prob for prob, _, _, _ in outcomes)
                self.assertAlmostEqual(total_p, 1.0, places=9)

    def test_seed_reproducibility(self):
        agent_cls = load_agent(ROOT / 'agent.py')
        r1 = run_episode(agent_cls, map_name='warehouse_a', seed=42, slip_probability=0.2)
        r2 = run_episode(agent_cls, map_name='warehouse_a', seed=42, slip_probability=0.2)
        self.assertEqual(r1, r2)


if __name__ == '__main__':
    unittest.main()
