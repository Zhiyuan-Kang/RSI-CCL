#!/usr/bin/env python3
"""Configuration sensitivity experiment for TECCL (num_chunks=1,2,4) and TACCL (num_chunks=1,2 & lowering QP cap)
to directly answer fair-comparison questions."""
import json
import pathlib
import sys
import time

ROOT = pathlib.Path('.')
SIMAI = os.environ.get('SIMAI_ROOT', './third_party/SimAI')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from bench.dag import make_task
from bench.topology import from_description
from run_ch6_fix_solvers_ft_ls import (
    solve_official_teccl_unicast,
    solve_taccl_clos_sketch,
    replay_on_ns3,
)

OUT_DIR = ROOT / 'runs' / 'ch6-solver-sensitivity-20261226'
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    results = {'teccl_chunks': [], 'taccl_chunks': []}

    # 1. TECCL num_chunks sensitivity on Leaf-Spine degraded n=8 (4 MiB) & Fat-Tree degraded n=16 (256 KiB)
    for tid, kind, n, scen, msg_bytes, limit_s in (
        ('ls-deg-n8', 'leaf_spine', 8, 'degraded', 4194304, 60.0),
        ('ft-deg-n16', 'fat_tree', 16, 'degraded', 262144, 90.0),
    ):
        task = make_task('allgather', n, msg_bytes, kind, pieces=1, scenario_name=scen)
        topo = from_description(task['topology'])
        for c in (1, 2, 4):
            t0 = time.time()
            flows, meta = solve_official_teccl_unicast(tid, kind, n, scen, num_chunks=c, time_limit_s=limit_s)
            dur_ns = None
            if flows:
                _, dur_ns, _ = replay_on_ns3(
                    flows, 'allgather', n, msg_bytes, kind, scen, c,
                    OUT_DIR / f'teccl_{tid}_c{c}', f'teccl_{tid}_c{c}',
                )
            row = {
                'topo': tid, 'n': n, 'bytes': msg_bytes, 'num_chunks': c,
                'status': meta.get('status'), 'wall_s': round(time.time() - t0, 2),
                'num_epochs': meta.get('num_epochs'), 'duration_ns': dur_ns,
            }
            results['teccl_chunks'].append(row)
            print('TECCL_SENS:', row, flush=True)

    # 2. TACCL num_chunks sensitivity on Fat-Tree degraded n=16 (256 KiB) & Leaf-Spine degraded n=8 (4 MiB)
    for tid, kind, n, scen, msg_bytes, limit_s in (
        ('ls-deg-n8', 'leaf_spine', 8, 'degraded', 4194304, 60.0),
        ('ft-deg-n16', 'fat_tree', 16, 'degraded', 262144, 90.0),
    ):
        task = make_task('allgather', n, msg_bytes, kind, pieces=1, scenario_name=scen)
        topo = from_description(task['topology'])
        for c in (1, 2, 4):
            t0 = time.time()
            flows, meta = solve_taccl_clos_sketch(topo, num_chunks=c, max_rounds=8, budget_s=limit_s)
            dur_ns = None
            if flows:
                _, dur_ns, _ = replay_on_ns3(
                    flows, 'allgather', n, msg_bytes, kind, scen, c,
                    OUT_DIR / f'taccl_{tid}_c{c}', f'taccl_{tid}_c{c}',
                )
            row = {
                'topo': tid, 'n': n, 'bytes': msg_bytes, 'num_chunks': c,
                'status': meta.get('status'), 'wall_s': round(time.time() - t0, 2),
                'variables': meta.get('variables'), 'rounds': meta.get('rounds') or meta.get('rounds_tried'),
                'duration_ns': dur_ns,
            }
            results['taccl_chunks'].append(row)
            print('TACCL_SENS:', row, flush=True)

    (OUT_DIR / 'sensitivity_summary.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print('DONE!', flush=True)


if __name__ == '__main__':
    main()
