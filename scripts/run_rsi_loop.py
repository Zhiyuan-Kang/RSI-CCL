"""CLI entrypoint for outer-loop RSI-CCL controlled evolution."""
import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bench.dag import make_task
from bench.multi_agent import OfflineRoles, ROLES, RoleChatProvider
from bench.rsi_distiller import DistillerAgent, SkepticAgent
from bench.rsi_gatekeeper import make_default_runner, run_outer_from_runs, run_rsi_evolution
from bench.rsi_store import RSIKnowledgeStore


def _default_splits():
    """Built-in disjoint Discovery / Gate Val / Held-out Test splits for quick pilot runs."""
    discovery = [
        make_task('allgather', 8, 65536, 'leaf_spine', 2, scenario_name='degraded'),
        make_task('allreduce', 8, 131072, 'leaf_spine', 2, scenario_name='base'),
    ]
    gate_val = [
        make_task('allgather', 8, 262144, 'leaf_spine', 2, scenario_name='degraded'),
        make_task('allreduce', 8, 524288, 'leaf_spine', 2, scenario_name='degraded'),
        make_task('allgather', 4, 4096, 'leaf_spine', 1, scenario_name='base'),
    ]
    heldout_test = [
        make_task('allgather', 16, 262144, 'leaf_spine', 2, scenario_name='degraded'),
        make_task('allreduce', 16, 524288, 'fat_tree', 2, scenario_name='base'),
    ]
    return discovery, gate_val, heldout_test


def _load_split_file(path):
    raw = json.loads(pathlib.Path(path).read_text(encoding='utf-8'))
    def _build(items):
        out = []
        for spec in items:
            if 'topology' in spec and isinstance(spec['topology'], dict):
                out.append(spec)
            else:
                out.append(make_task(
                    spec['op'], int(spec['n']), int(spec['bytes']),
                    spec.get('topology', 'leaf_spine'), int(spec.get('pieces', 1)),
                    scenario_name=spec.get('scenario'), bw=int(spec.get('bw_gbps', 100)),
                ))
        return out
    return _build(raw['discovery']), _build(raw['gate_val']), _build(raw.get('heldout_test', []))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('inner_only', 'inner_then_outer', 'outer_only'), default='inner_then_outer',
                   help='inner_only: synthesize schedules using frozen active KB; inner_then_outer: full RSI loop; outer_only: distill+gate from --from-runs')
    p.add_argument('--from-runs', nargs='+', help='existing completed inner-loop run dirs for --mode outer_only')
    p.add_argument('--provider', choices=('offline', 'chat'), default='offline')
    p.add_argument('--evaluation', choices=('semantic', 'native'), default='semantic')
    p.add_argument('--store-dir', required=True, help='directory for versioned RSI knowledge store')
    p.add_argument('--out', required=True, help='output directory for evolution artifacts')
    p.add_argument('--splits-json', help='optional JSON with discovery/gate_val/heldout_test task specs')
    p.add_argument('--seed-library', help='optional existing candidate_library.json to seed store as candidates')
    p.add_argument('--iterations', type=int, default=3)
    p.add_argument('--max-cards', type=int, default=2, help='max candidate cards proposed per distill step')
    p.add_argument('--rounds', type=int, default=2, help='inner-loop search rounds per task')
    p.add_argument('--max-simulations', type=int, default=2, help='generated-candidate simulation budget per task')
    p.add_argument('--max-replans', type=int, default=1, help='maximum runtime replans per task')
    p.add_argument('--min-support', type=int, default=2, help='minimum gate_val wins required for promotion')
    p.add_argument('--min-gain', type=float, default=0.02, help='minimum mean gain ratio required for promotion')
    p.add_argument('--min-win-rate', type=float, default=0.50, help='minimum matched win rate required for promotion')
    p.add_argument('--max-regression', type=float, default=0.05, help='maximum single-case regression tolerance')
    p.add_argument('--early-stop-patience', type=int, default=2)
    p.add_argument('--enable-skeptic', action='store_true', default=False)
    p.add_argument('--enable-loo-ablation', action='store_true', default=False)
    p.add_argument('--simai', default=os.environ.get('SIMAI_ROOT', './third_party/SimAI'))
    p.add_argument('--base-url', default='https://api.example.com/v1')
    p.add_argument('--model', default='deepseek/deepseek-flash')
    p.add_argument('--key-env', default='LLM_API_KEY')
    p.add_argument('--model-timeout', type=float, default=1200)
    p.add_argument('--max-completion-tokens', type=int, default=65536)
    args = p.parse_args()

    if args.seed_library:
        store = RSIKnowledgeStore(args.store_dir)
        store.seed_from_library(args.seed_library, default_status='candidate', enforce_inductive_bias=False)

    discovery, gate_val, heldout_test = _load_split_file(args.splits_json) if args.splits_json else _default_splits()

    if args.provider == 'offline':
        providers = {r: OfflineRoles(r) for r in ROLES}
        distiller = DistillerAgent(ROOT, offline=True)
        skeptic = SkepticAgent(ROOT, offline=True) if args.enable_skeptic else None
    else:
        if not args.base_url or not args.model:
            raise ValueError('chat provider requires --base-url and --model')
        providers = {
            r: RoleChatProvider(args.base_url, args.model, args.key_env,
                                timeout=args.model_timeout, max_completion_tokens=args.max_completion_tokens)
            for r in ROLES
        }
        distiller = DistillerAgent(
            ROOT, provider=RoleChatProvider(args.base_url, args.model, args.key_env,
                                            timeout=args.model_timeout, max_completion_tokens=args.max_completion_tokens)
        )
        skeptic = DistillerAgent if False else (
            SkepticAgent(ROOT, provider=RoleChatProvider(args.base_url, args.model, args.key_env,
                                                         timeout=args.model_timeout, max_completion_tokens=args.max_completion_tokens))
            if args.enable_skeptic else None
        )

    runner = make_default_runner(ROOT, args.simai, providers, rounds=args.rounds, evaluation=args.evaluation,
                                 max_simulations=args.max_simulations, max_replans=args.max_replans)

    if args.mode == 'inner_only':
        store = RSIKnowledgeStore(args.store_dir)
        out_root = pathlib.Path(args.out).resolve()
        out_root.mkdir(parents=True, exist_ok=True)
        tasks = heldout_test or discovery
        rows = []
        for idx, task in enumerate(tasks):
            run_dir = out_root / f'task-{idx:02d}'
            res = runner(task, str(store.library_path), None, run_dir)
            rows.append({
                'task_index': idx,
                'op': task['op'],
                'n': task['n'],
                'topology': task['topology']['kind'],
                'outcome': res.get('outcome'),
                'speedup_vs_baseline': res.get('speedup_vs_baseline'),
                'rsi_knowledge_used': res.get('rsi_knowledge_used', []),
                'error': res.get('error'),
            })
        report = {'schema_version': 1, 'mode': 'inner_only', 'active_card_ids': [c['id'] for c in store.active_cards()], 'results': rows}
        (out_root / 'inner_only_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    if args.mode == 'outer_only':
        if not args.from_runs:
            raise ValueError('--mode outer_only requires --from-runs <dir1> [dir2 ...]')
        report = run_outer_from_runs(
            root=ROOT,
            store_dir=args.store_dir,
            out_dir=args.out,
            source_run_dirs=args.from_runs,
            gate_val_tasks=gate_val,
            runner_fn=runner,
            distiller=distiller,
            skeptic=skeptic,
            enable_skeptic=args.enable_skeptic,
            max_cards=args.max_cards,
            min_support=args.min_support,
            min_gain=args.min_gain,
            min_win_rate=args.min_win_rate,
            max_regression=args.max_regression,
            simai=args.simai,
            evaluation=args.evaluation,
            rounds=args.rounds,
            max_simulations=args.max_simulations,
            max_replans=args.max_replans,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0

    report = run_rsi_evolution(
        root=ROOT,
        store_dir=args.store_dir,
        out_dir=args.out,
        discovery_tasks=discovery,
        gate_val_tasks=gate_val,
        heldout_test_tasks=heldout_test,
        runner_fn=runner,
        distiller=distiller,
        skeptic=skeptic,
        enable_skeptic=args.enable_skeptic,
        max_iterations=args.iterations,
        max_cards_per_iter=args.max_cards,
        min_support=args.min_support,
        min_gain=args.min_gain,
            min_win_rate=args.min_win_rate,
            max_regression=args.max_regression,
        early_stop_patience=args.early_stop_patience,
        enable_loo_ablation=args.enable_loo_ablation,
        simai=args.simai,
        evaluation=args.evaluation,
        rounds=args.rounds,
        max_simulations=args.max_simulations,
        max_replans=args.max_replans,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
