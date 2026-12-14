"""Kiểm thử toàn diện cho agent.py và kiểm thử chéo (cross-testing) các tác tử của nhóm."""

import unittest
from pathlib import Path

from core.environment import ACTIONS, Config, MAPS, Warehouse
from core.runner import evaluate, load_agent, run_episode

ROOT = Path(__file__).resolve().parents[1]
BASE_3_MAPS = ['warehouse_a', 'warehouse_b', 'warehouse_c']


class TestAgentSubmission(unittest.TestCase):
    """Kiểm thử giao diện, độ chính xác mô hình, trường hợp biên và tổng quát hóa của agent.py."""

    def setUp(self):
        self.agent_cls = load_agent(ROOT / 'agent.py')

    def test_api_and_valid_actions_on_base_maps(self):
        for map_name in BASE_3_MAPS:
            res = run_episode(self.agent_cls, map_name=map_name, seed=0, slip_probability=0.2)
            self.assertGreater(res['steps'], 0)
            for frame in res['trajectory'][1:]:
                self.assertIn(frame['action'], ACTIONS)

    def test_standard_3maps_benchmark_slip_02(self):
        """Kiểm thử chuẩn theo đề bài: 3 bản đồ gốc × 10 seeds = 30 lượt, slip = 0.2."""
        res = evaluate(self.agent_cls, maps=BASE_3_MAPS, seeds=range(10), slip_probability=0.2)
        self.assertEqual(res['episodes'], 30)
        self.assertEqual(res['success_rate'], 1.0)
        self.assertGreater(res['mean_reward'], 11.0)

    def test_deterministic_and_extreme_slip_edge_cases(self):
        """Kiểm thử trường hợp biên slip = 0.0 (xác định) và slip = 1.0 (trượt hoàn toàn)."""
        res_det = evaluate(self.agent_cls, maps=BASE_3_MAPS, seeds=range(3), slip_probability=0.0)
        self.assertEqual(res_det['success_rate'], 1.0)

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

    def test_unseen_rectangular_map_generalization(self):
        """Kiểm thử tổng quát hóa trên bản đồ ẩn hình chữ nhật (6×10, không phải 8×8)."""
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
        self.assertEqual(ag.r_collision, -3.0)
        self.assertEqual(ag.r_pickup, 5.0)
        self.assertEqual(ag.r_delivery, 25.0)
        self.assertEqual(ag.r_shaping, 0.0)
        self.assertIn(ag.act(obs), ACTIONS)

    def test_transition_model_matches_environment_exactly(self):
        """Xác minh mô hình chuyển trạng thái nội bộ của agent.py khớp 100% core/environment.py."""
        env = Warehouse('warehouse_hard', seed=0, config=Config(slip_probability=0.25))
        ag = self.agent_cls()
        obs = env.reset()
        ag.reset(obs)

        states = sorted(ag.state_to_idx.keys(), key=lambda x: ag.state_to_idx[x])
        packed = ag._build_packed_transitions(states, gamma=1.0)
        term_idx = len(states)

        for s_idx, a0, a1, a2, a3 in packed:
            r, c, cargo = states[s_idx]
            env_state = (r, c, bool(cargo))
            for action, entry in zip(ACTIONS, (a0, a1, a2, a3)):
                env_outcomes = env.transition_outcomes(env_state, action)
                env_exp_r = sum(p * rew for p, _, rew, _ in env_outcomes)
                env_nxt = {}
                for p, ns, _, term in env_outcomes:
                    if not term:
                        idx = ag.state_to_idx[(ns[0], ns[1], int(ns[2]))]
                        env_nxt[idx] = env_nxt.get(idx, 0.0) + p

                ag_exp_r = entry[0]
                ag_nxt = {}
                for p_slot, n_slot in ((entry[1], entry[2]), (entry[3], entry[4]), (entry[5], entry[6])):
                    if p_slot > 0.0 and n_slot != term_idx:
                        ag_nxt[n_slot] = ag_nxt.get(n_slot, 0.0) + p_slot

                self.assertAlmostEqual(ag_exp_r, env_exp_r, places=9)
                self.assertEqual(set(ag_nxt.keys()), set(env_nxt.keys()))
                for k in env_nxt:
                    self.assertAlmostEqual(ag_nxt[k], env_nxt[k], places=9)

    def test_fallback_modes_for_large_horizon_and_40x40(self):
        """Kiểm thử chế độ Finite-Horizon trên map 40×40 (H=100) và fallback VI khi H cực lớn."""
        if 'warehouse_40x40' in MAPS:
            env_40 = Warehouse('warehouse_40x40', seed=0, config=Config(slip_probability=0.2, max_steps=100))
            ag_40 = self.agent_cls()
            obs_40 = env_40.reset()
            ag_40.reset(obs_40)
            self.assertEqual(ag_40.mode, 'finite_horizon')
            self.assertIn(ag_40.act(obs_40), ACTIONS)

        env_huge_h = Warehouse('warehouse_a', seed=0, config=Config(slip_probability=0.2, max_steps=10000))
        ag_vi = self.agent_cls()
        obs_vi = env_huge_h.reset()
        ag_vi.reset(obs_vi)
        self.assertEqual(ag_vi.mode, 'value_iteration')
        self.assertIn(ag_vi.act(obs_vi), ACTIONS)


class TestCrossAgentVerification(unittest.TestCase):
    """Kiểm thử chéo các phiên bản thuật toán của nhóm (BFS, A*, Risk-A*, MDP, Risk-MDP, Finite-MDP, agent.py)."""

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
            results[fname] = res

        # Phiên bản nộp chính thức agent.py phải đạt mean_reward >= baseline BFS và A*
        self.assertGreaterEqual(results['agent.py']['mean_reward'], results['bfs.py']['mean_reward'])
        self.assertGreaterEqual(results['agent.py']['mean_reward'], results['a_star.py']['mean_reward'])

    def test_finite_horizon_beats_baselines_under_high_slip(self):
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
