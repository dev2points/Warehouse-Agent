"""Kiểm thử toàn diện cho agent.py"""

import unittest
from pathlib import Path

from core.environment import ACTIONS, Config, Warehouse
from core.runner import evaluate, load_agent, run_episode

ROOT = Path(__file__).resolve().parents[1]
BASE_3_MAPS = ['warehouse_a', 'warehouse_b', 'warehouse_c']


class TestAgentSubmission(unittest.TestCase):
    """Kiểm thử API, trường hợp biên, tổng quát hóa và độ khớp mô hình của agent.py."""

    def setUp(self):
        self.agent_cls = load_agent(ROOT / 'agent.py')

    def test_api_and_valid_actions_on_base_maps(self):
        for map_name in BASE_3_MAPS:
            res = run_episode(self.agent_cls, map_name=map_name, seed=0, slip_probability=0.2)
            self.assertGreater(res['steps'], 0)
            for frame in res['trajectory'][1:]:
                self.assertIn(frame['action'], ACTIONS)

    def test_standard_3maps_benchmark_slip_02(self):
        """Kiểm thử chuẩn theo đề bài: 3 bản đồ gốc x 10 seeds = 30 lượt, slip = 0.2."""
        res = evaluate(self.agent_cls, maps=BASE_3_MAPS, seeds=range(10), slip_probability=0.2)
        self.assertEqual(res['episodes'], 30)
        self.assertEqual(res['success_rate'], 1.0)
        self.assertIsNotNone(res['mean_steps_successful'])
        self.assertGreater(res['mean_reward'], 11.0)

    def test_edge_cases_slip_horizon_and_none_rewards(self):
        """Kiểm thử trường hợp biên: slip=0.0, slip=1.0, steps_remaining=0 và rewards=None."""
        # Xác định (slip = 0.0)
        res_det = evaluate(self.agent_cls, maps=BASE_3_MAPS, seeds=range(3), slip_probability=0.0)
        self.assertEqual(res_det['success_rate'], 1.0)

        # Trượt hoàn toàn (slip = 1.0)
        env_slip1 = Warehouse('warehouse_a', seed=0, config=Config(slip_probability=1.0, max_steps=30))
        ag = self.agent_cls()
        obs = env_slip1.reset()
        ag.reset(obs)
        for _ in range(10):
            if env_slip1.done:
                break
            act = ag.act(obs)
            self.assertIn(act, ACTIONS)
            obs, _, _, _ = env_slip1.step(act)

        # Phòng thủ khi steps_remaining=0 hoặc rewards=None
        obs_edge = dict(obs)
        obs_edge['steps_remaining'] = 0
        obs_edge['rewards'] = None
        ag_edge = self.agent_cls()
        ag_edge.reset(obs_edge)
        self.assertEqual(ag_edge.horizon, 1)
        self.assertIn(ag_edge.act(obs_edge), ACTIONS)

    def test_unseen_rectangular_map_generalization(self):
        """Kiểm thử tổng quát hóa trên bản đồ ẩn hình chữ nhật 6x10 (không hard-code)."""
        custom_grid = [
            'S..#....G.',
            '.#.#.####.',
            '.#......#.',
            '.####.#.#.',
            '....#.#P..',
            '.##...###.',
        ]
        env = Warehouse(grid=custom_grid, seed=7, config=Config(slip_probability=0.2, max_steps=100))
        ag = self.agent_cls()
        obs = env.reset()
        ag.reset(obs)
        while not env.done:
            action = ag.act(obs)
            self.assertIn(action, ACTIONS)
            obs, _, _, info = env.step(action)
        self.assertTrue(info['success'])

    def test_dynamic_custom_rewards_parsing(self):
        """Xác minh agent.py đọc động bảng thưởng từ obs['rewards'] thay vì hard-code."""
        custom_cfg = Config(
            slip_probability=0.2,
            step_penalty=-0.25,
            collision_penalty=-3.0,
            pickup_reward=5.0,
            delivery_reward=25.0,
            shaping_weight=0.0,
        )
        env = Warehouse('warehouse_a', seed=0, config=custom_cfg)
        ag = self.agent_cls()
        obs = env.reset()
        ag.reset(obs)
        self.assertEqual(ag.r_step, -0.25)
        self.assertEqual(ag.r_bump, -3.0)
        self.assertEqual(ag.r_pickup, 5.0)
        self.assertEqual(ag.r_goal, 25.0)
        self.assertEqual(ag.r_shaping, 0.0)
        self.assertIn(ag.act(obs), ACTIONS)

    def test_transition_model_matches_environment_exactly(self):
        """Xác minh hàm _transitions của agent.py khớp 100% với core/environment.py."""
        env = Warehouse('warehouse_hard', seed=0, config=Config(slip_probability=0.25))
        ag = self.agent_cls()
        obs = env.reset()
        ag.reset(obs)

        for state in env.all_states():
            if env.terminal(state):
                continue
            for action in ACTIONS:
                env_outcomes = env.transition_outcomes(state, action)
                ag_outcomes = ag._transitions(state, action)

                # Gom các nhánh trùng nhau của agent để so sánh trực tiếp với env
                ag_merged = {}
                for prob, nxt, rew, done in ag_outcomes:
                    key = (nxt, round(rew, 9), done)
                    ag_merged[key] = ag_merged.get(key, 0.0) + prob

                env_merged = {
                    (nxt, round(rew, 9), done): prob
                    for prob, nxt, rew, done in env_outcomes
                }

                self.assertEqual(set(ag_merged.keys()), set(env_merged.keys()))
                for k in env_merged:
                    self.assertAlmostEqual(ag_merged[k], env_merged[k], places=9)


class TestCrossAgentVerification(unittest.TestCase):
    """Kiểm thử chéo các phiên bản thuật toán trong repo (BFS, A*, Risk-A*, MDP, Risk-MDP, Finite-MDP, agent.py)."""

    def test_all_team_agents_valid_on_standard_benchmark(self):
        agent_files = [
            'bfs.py',
            'a_star.py',
            'risk_a_star.py',
            'mdp.py',
            'risk_mdp.py',
            'finite_mdp.py',
            'agent.py',
        ]
        results = {}
        for fname in agent_files:
            path = ROOT / fname
            if not path.is_file():
                continue
            cls = load_agent(path)
            res = evaluate(cls, maps=BASE_3_MAPS, seeds=range(10), slip_probability=0.2)
            self.assertEqual(res['episodes'], 30, f'{fname}: sai số lượng episode')
            self.assertEqual(res['success_rate'], 1.0, f'{fname}: không đạt 100% trên 3 map gốc')
            self.assertIsNotNone(res['mean_steps_successful'])
            results[fname] = res

        # Phiên bản nộp agent.py phải đạt mean_reward >= baseline BFS và A*
        self.assertGreaterEqual(results['agent.py']['mean_reward'], results['bfs.py']['mean_reward'])
        self.assertGreaterEqual(results['agent.py']['mean_reward'], results['a_star.py']['mean_reward'])

    def test_agent_beats_baselines_under_high_slip(self):
        """Kiểm thử chéo ở xác suất trượt cao (slip=0.5): agent.py vượt A* về reward."""
        astar_cls = load_agent(ROOT / 'a_star.py')
        final_cls = load_agent(ROOT / 'agent.py')
        maps = ['warehouse_a', 'warehouse_b', 'warehouse_c', 'warehouse_hard']
        r_base = evaluate(astar_cls, maps=maps, seeds=range(10), slip_probability=0.5)
        r_final = evaluate(final_cls, maps=maps, seeds=range(10), slip_probability=0.5)
        self.assertGreaterEqual(r_final['success_rate'], r_base['success_rate'])
        self.assertGreater(r_final['mean_reward'], r_base['mean_reward'])


if __name__ == '__main__':
    unittest.main()
