#!/usr/bin/env python3
"""Replay verified Multi-Rail-TriHet macro schedules (n=8..256) and baselines on SimAI/ns-3
to measure both schedule communication completion time and End-to-End Optimization Time."""
import json
import pathlib
import sys
import time

ROOT = pathlib.Path('.')
SIMAI = os.environ.get('SIMAI_ROOT', './third_party/SimAI')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))

from bench.agent import evaluate
from bench.dag import audit_plan, decode, make_task, ring_candidate
from bench.topology import from_description
try:
    from bench.baselines import baseline_candidates
except Exception:
    baseline_candidates = None

MACRO_DIR = ROOT / 'runs' / 'ch6-step2-20261214' / 'trihet_valid_macro'
OUT_DIR = ROOT / 'runs' / 'ch6-trihet-e2e-ns3-20261225'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact Valid Schedule Synthesis Time (s) from Fig. 11 (verified first-attempt macro runs)
SYNTH_TIME_S = {
    8: 13.23,
    16: 5.95,
    32: 5.45,
    64: 4.16,
    128: 14.11,
    256: 21.95,
}


def main():
    rows = []
    for n in (8, 16, 32, 64, 128, 256):
        task = make_task('allgather', n, 65536, 'rail_optimized', pieces=1, scenario_name='degraded')
        topo = from_description(task['topology'])
        macro_path = MACRO_DIR / f'macro_n{n}.json'
        raw_text = macro_path.read_text(encoding='utf-8')
        plan = decode(raw_text, task)
        audit_plan(plan, task, topo)

        # Simulate synthesized macro schedule
        t0 = time.time()
        sim_dir = OUT_DIR / f'n{n}_macro'
        sim_dir.mkdir(parents=True, exist_ok=True)
        res_macro = evaluate(ROOT, SIMAI, task, topo, plan, sim_dir, timeout=600)
        t_sim_macro = time.time() - t0
        dur_macro = res_macro.get('duration_ns')

        # Simulate Ring and other baselines for comparison
        b_plans = {'ring': decode(json.dumps(ring_candidate(task)), task)}
        if baseline_candidates is not None:
            for bname, braw in baseline_candidates(task, topo).items():
                if bname in ('ring', 'recursive_doubling', 'hierarchical', 'tree', 'bruck'):
                    try:
                        b_plans[bname] = decode(json.dumps(braw), task) if isinstance(braw, dict) and 'stages' not in braw else braw
                    except Exception:
                        pass
        base_durs = {}
        for bname, bplan in b_plans.items():
            try:
                audit_plan(bplan, task, topo)
                bdir = OUT_DIR / f'n{n}_base_{bname}'
                bdir.mkdir(parents=True, exist_ok=True)
                bres = evaluate(ROOT, SIMAI, task, topo, bplan, bdir, timeout=600)
                if bres.get('status') == 'completed' and bres.get('duration_ns'):
                    base_durs[bname] = bres['duration_ns']
            except Exception as e:
                base_durs[bname] = f'err:{e}'

        valid_bases = {k: v for k, v in base_durs.items() if isinstance(v, (int, float))}
        best_base_name = min(valid_bases, key=valid_bases.get) if valid_bases else None
        best_base_ns = valid_bases[best_base_name] if best_base_name else None
        ring_ns = valid_bases.get('ring')

        e2e_s = round(SYNTH_TIME_S[n] + t_sim_macro, 2)
        row = {
            'n': n,
            'transfers': sum(len(st) if isinstance(st, list) else len(st.get('transfers', [])) for st in plan.get('stages', [])),
            'valid_synth_s': SYNTH_TIME_S[n],
            'ns3_sim_s': round(t_sim_macro, 2),
            'e2e_opt_s': e2e_s,
            'macro_status': res_macro.get('status'),
            'macro_dur_ns': dur_macro,
            'best_base_name': best_base_name,
            'best_base_ns': best_base_ns,
            'ring_ns': ring_ns,
            'speedup_vs_ring': round(ring_ns / dur_macro, 2) if (ring_ns and dur_macro) else None,
            'speedup_vs_best_base': round(best_base_ns / dur_macro, 2) if (best_base_ns and dur_macro) else None,
            'all_bases': base_durs,
        }
        rows.append(row)
        print(
            f'n={n:3d} | synth={row["valid_synth_s"]:5.2f}s sim={row["ns3_sim_s"]:6.2f}s e2e={row["e2e_opt_s"]:6.2f}s '
            f'| macro={dur_macro}ns | best_base({best_base_name})={best_base_ns}ns | ring={ring_ns}ns '
            f'| vs_ring={row["speedup_vs_ring"]}x vs_best={row["speedup_vs_best_base"]}x',
            flush=True,
        )

    out_json = OUT_DIR / 'trihet_e2e_summary.json'
    out_json.write_text(json.dumps({'rows': rows}, indent=2), encoding='utf-8')
    print(f'Saved {out_json}', flush=True)


if __name__ == '__main__':
    main()
