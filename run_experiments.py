"""Script chạy thực nghiệm tái lập cho Smart Warehouse AI Challenge.

Tạo đầy đủ các tệp kết quả JSON và bảng tổng hợp Markdown trong thư mục `results/`
với đủ 4 chỉ số bắt buộc theo đề bài:
    - success_rate
    - mean_reward
    - mean_steps
    - mean_steps_successful

Chạy từ thư mục gốc dự án:
    python run_experiments.py
"""

import json
import statistics
import time
from pathlib import Path

from core.environment import MAPS
from core.runner import load_agent, run_episode

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / 'results'

BASE_3_MAPS = ['warehouse_a', 'warehouse_b', 'warehouse_c']
ALL_9_MAPS = list(MAPS.keys())
MAPS_8X8 = [m for m in ALL_9_MAPS if len(MAPS[m]) == 8 and len(MAPS[m][0]) == 8]


def count_collisions(trajectory):
    """Đếm số lần va tường/biên trong 1 episode (vị trí không đổi sau khi hành động)."""
    collisions = 0
    for prev, curr in zip(trajectory, trajectory[1:]):
        if curr['position'] == prev['position']:
            collisions += 1
    return collisions


def eval_detailed(agent_cls, maps, seeds, slip=0.20, max_steps=100, keep_episodes=False):
    """Đánh giá agent với đầy đủ 4 chỉ số chuẩn + số lần va tường và thời gian chạy."""
    t0 = time.perf_counter()
    episodes = []
    collisions_list = []

    for map_name in maps:
        for seed in seeds:
            ep = run_episode(
                agent_cls,
                map_name=map_name,
                seed=seed,
                slip_probability=slip,
                max_steps=max_steps,
                capture=True,
            )
            colls = count_collisions(ep['trajectory'])
            collisions_list.append(colls)
            episodes.append({
                'map': ep['map'],
                'seed': ep['seed'],
                'success': ep['success'],
                'steps': ep['steps'],
                'total_reward': ep['total_reward'],
                'collisions': colls,
            })

    elapsed = round(time.perf_counter() - t0, 3)
    succ_steps = [e['steps'] for e in episodes if e['success']]
    summary = {
        'episodes': len(episodes),
        'maps': list(maps),
        'seeds_count': len(list(seeds)),
        'slip_probability': slip,
        'max_steps': max_steps,
        'success_rate': round(sum(e['success'] for e in episodes) / len(episodes), 4),
        'mean_reward': round(statistics.mean(e['total_reward'] for e in episodes), 3),
        'mean_steps': round(statistics.mean(e['steps'] for e in episodes), 2),
        'mean_steps_successful': round(statistics.mean(succ_steps), 2) if succ_steps else None,
        'mean_collisions': round(statistics.mean(collisions_list), 2),
        'runtime_sec': elapsed,
    }
    if keep_episodes:
        summary['results'] = episodes
    return summary


def save_json(filename, payload):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / filename
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    return out_path


def fmt_mss(val):
    return 'N/A' if val is None else f'{val:.2f}'


def write_summary_md(std_3, bench_9, slip_3, slip_9, gamma_study, horizon_study):
    lines = [
        '# TỔNG HỢP KẾT QUẢ THỰC NGHIỆM — SMART WAREHOUSE AI CHALLENGE',
        '',
        '> Tái lập hoàn toàn bằng lệnh `python run_experiments.py` (sử dụng `agent.py` bản Finite-Horizon MDP dùng `dict`, `gamma = 0.999`).',
        '',
        '## 1. Đánh giá chuẩn theo đề bài (3 bản đồ gốc × 10 seeds = 30 lượt, `slip = 0.2`)',
        '',
        '| Phiên bản Agent | Success Rate | Mean Reward | Mean Steps | Mean Steps (Successful) | Va tường TB | Thời gian (30 lượt) |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for label, s in std_3.items():
        lines.append(
            f"| {label} | {s['success_rate']*100:.1f}% | {s['mean_reward']:.3f} | "
            f"{s['mean_steps']:.2f} | {fmt_mss(s['mean_steps_successful'])} | "
            f"{s['mean_collisions']:.2f} | {s['runtime_sec']:.3f}s |"
        )

    lines += [
        '',
        '## 2. Đánh giá mở rộng tách riêng trên 9 bản đồ (gồm `20×20`, `30×30`, `40×40` × 10 seeds = 90 lượt, `slip = 0.2`)',
        '',
        '| Phiên bản Agent | Success Rate | Mean Reward | Mean Steps | Mean Steps (Successful) | Va tường TB | Thời gian (90 lượt) |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for label, s in bench_9.items():
        lines.append(
            f"| {label} | {s['success_rate']*100:.1f}% | {s['mean_reward']:.3f} | "
            f"{s['mean_steps']:.2f} | {fmt_mss(s['mean_steps_successful'])} | "
            f"{s['mean_collisions']:.2f} | {s['runtime_sec']:.2f}s |"
        )

    lines += [
        '',
        '## 3. Thí nghiệm thay đổi điều kiện môi trường: `slip_probability`',
        '',
        '### 3.1. Trên 3 bản đồ gốc × 10 seeds = 30 lượt/mức',
        '',
        '| `slip` | Phiên bản Agent | Success Rate | Mean Reward | Mean Steps | Mean Steps (Successful) |',
        '|---:|---|---:|---:|---:|---:|',
    ]
    for slip_key, agents_data in slip_3.items():
        for label, s in agents_data.items():
            lines.append(
                f"| {slip_key} | {label} | {s['success_rate']*100:.1f}% | {s['mean_reward']:.3f} | "
                f"{s['mean_steps']:.2f} | {fmt_mss(s['mean_steps_successful'])} |"
            )

    lines += [
        '',
        '### 3.2. Trên toàn bộ 9 bản đồ × 10 seeds = 90 lượt/mức',
        '',
        '| `slip` | Phiên bản Agent | Success Rate | Mean Reward | Mean Steps | Mean Steps (Successful) |',
        '|---:|---|---:|---:|---:|---:|',
    ]
    for slip_key, agents_data in slip_9.items():
        for label, s in agents_data.items():
            lines.append(
                f"| {slip_key} | {label} | {s['success_rate']*100:.1f}% | {s['mean_reward']:.3f} | "
                f"{s['mean_steps']:.2f} | {fmt_mss(s['mean_steps_successful'])} |"
            )

    lines += [
        '',
        '## 4. Thí nghiệm thay đổi tham số `gamma` trên `agent.py` (9 bản đồ × 10 seeds = 90 lượt, `slip = 0.3`)',
        '',
        '| `gamma` | Success Rate | Mean Reward | Mean Steps | Mean Steps (Successful) |',
        '|---:|---:|---:|---:|---:|',
    ]
    for g_key, s in gamma_study.items():
        lines.append(
            f"| {g_key} | {s['success_rate']*100:.2f}% | {s['mean_reward']:.3f} | "
            f"{s['mean_steps']:.2f} | {fmt_mss(s['mean_steps_successful'])} |"
        )

    lines += [
        '',
        '## 5. Thí nghiệm giới hạn bước `max_steps` (6 bản đồ 8×8 × 15 seeds = 90 lượt, `slip = 0.35`)',
        '',
        '| `max_steps` | Phiên bản Agent | Success Rate | Mean Reward | Mean Steps | Mean Steps (Successful) |',
        '|---:|---|---:|---:|---:|---:|',
    ]
    for h_key, agents_data in horizon_study.items():
        for label, s in agents_data.items():
            lines.append(
                f"| {h_key} | {label} | {s['success_rate']*100:.1f}% | {s['mean_reward']:.3f} | "
                f"{s['mean_steps']:.2f} | {fmt_mss(s['mean_steps_successful'])} |"
            )

    out_md = RESULTS_DIR / 'experiment_summary.md'
    out_md.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out_md


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    all_agents = [
        ('BFS (Baseline)', 'bfs.py'),
        ('A* (Baseline)', 'a_star.py'),
        ('Risk-Aware A*', 'risk_a_star.py'),
        ('MDP (Value Iteration)', 'mdp.py'),
        ('Risk-Aware MDP', 'risk_mdp.py'),
        ('agent.py (Finite-Horizon MDP)', 'agent.py'),
    ]
    sweep_agents = [
        ('BFS (Baseline)', 'bfs.py'),
        ('A* (Baseline)', 'a_star.py'),
        ('Risk-Aware A*', 'risk_a_star.py'),
        ('MDP (Value Iteration)', 'mdp.py'),
        ('agent.py (Finite-Horizon MDP)', 'agent.py'),
    ]

    loaded = {fname: load_agent(ROOT / fname) for _, fname in all_agents}

    # 1. Đánh giá chuẩn theo đề bài: 3 bản đồ gốc x 10 seeds = 30 lượt, slip = 0.2
    print('[1/5] Benchmark chuan: 3 ban do goc x 10 seeds (slip=0.2)...', flush=True)
    std_3 = {}
    for label, fname in all_agents:
        res = eval_detailed(loaded[fname], BASE_3_MAPS, range(10), slip=0.20, keep_episodes=True)
        std_3[label] = res
        save_json(f'eval_{Path(fname).stem}_3maps_10seeds.json', res)
    save_json('benchmark_standard_3maps_10seeds.json', std_3)

    # 2. Đánh giá mở rộng tách riêng: 9 bản đồ x 10 seeds = 90 lượt, slip = 0.2
    print('[2/5] Benchmark mo rong: 9 ban do x 10 seeds (slip=0.2)...', flush=True)
    bench_9 = {}
    for label, fname in all_agents:
        res = eval_detailed(loaded[fname], ALL_9_MAPS, range(10), slip=0.20, keep_episodes=False)
        bench_9[label] = res
    save_json('benchmark_extended_9maps_10seeds.json', bench_9)

    # 3. Thí nghiệm thay đổi slip_probability (3 bản đồ gốc & 9 bản đồ mở rộng)
    print('[3/5] Thi nghiem thay doi slip_probability (0.0 -> 0.4)...', flush=True)
    slips = [0.0, 0.1, 0.2, 0.3, 0.4]
    slip_3 = {}
    slip_9 = {}
    for p in slips:
        p_key = f'{p:.1f}'
        slip_3[p_key] = {}
        slip_9[p_key] = {}
        for label, fname in sweep_agents:
            slip_3[p_key][label] = eval_detailed(loaded[fname], BASE_3_MAPS, range(10), slip=p)
            slip_9[p_key][label] = eval_detailed(loaded[fname], ALL_9_MAPS, range(10), slip=p)
    save_json('slip_sensitivity_3maps.json', slip_3)
    save_json('slip_sensitivity_9maps.json', slip_9)

    # 4. Thí nghiệm tham số gamma trên agent.py (9 bản đồ x 10 seeds, slip = 0.3)
    print('[4/5] Thi nghiem tham so gamma tren agent.py (slip=0.3)...', flush=True)
    agent_cls = loaded['agent.py']
    gamma_study = {}
    for g in (0.8, 0.9, 0.95, 0.99, 0.999, 1.0):
        def make_cls(gamma_val=g):
            class _GammaAgent(agent_cls):
                def __init__(self):
                    super().__init__(gamma=gamma_val)
            return _GammaAgent

        gamma_study[str(g)] = eval_detailed(make_cls(), ALL_9_MAPS, range(10), slip=0.30)
    save_json('gamma_study_9maps_slip03.json', gamma_study)

    # 5. Thí nghiệm giới hạn bước max_steps (6 bản đồ 8x8 x 15 seeds, slip = 0.35)
    print('[5/5] Thi nghiem gioi han buoc max_steps (6 ban do 8x8, slip=0.35)...', flush=True)
    horizon_agents = [
        ('A* (Baseline)', 'a_star.py'),
        ('Risk-Aware A*', 'risk_a_star.py'),
        ('MDP (Value Iteration)', 'mdp.py'),
        ('agent.py (Finite-Horizon MDP)', 'agent.py'),
    ]
    horizon_study = {}
    for h in (20, 25, 30, 40, 60, 100):
        h_key = str(h)
        horizon_study[h_key] = {}
        for label, fname in horizon_agents:
            horizon_study[h_key][label] = eval_detailed(
                loaded[fname], MAPS_8X8, range(15), slip=0.35, max_steps=h
            )
    save_json('horizon_study_8x8_slip035.json', horizon_study)

    summary_path = write_summary_md(std_3, bench_9, slip_3, slip_9, gamma_study, horizon_study)
    print('Hoan tat! Da luu ket qua tai:', summary_path, flush=True)


if __name__ == '__main__':
    main()
