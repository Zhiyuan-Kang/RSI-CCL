#!/usr/bin/env python3
"""Build LOO-pruned + predicate-narrowed 5-card Active KB (v77) and run paired kimi-k3 A/B re-test."""
import argparse
import concurrent.futures
import copy
import hashlib
import json
import os
import pathlib
import sys
import time

ROOT = pathlib.Path('.')
sys.path.insert(0, str(ROOT))

from bench.dag import make_task
from bench.multi_agent import ROLES, RoleChatProvider, search
from bench.rsi_gatekeeper import card_matches_task

SRC_FROZEN = ROOT / 'runs' / 'paired-static-active-v76-1224' / 'frozen.json'
PRUNED_DIR = ROOT / 'knowledge' / 'rsi' / 'store-v5-pruned'
PRUNED_KB = PRUNED_DIR / 'library.json'


def build_pruned_kb():
    data = json.loads(SRC_FROZEN.read_text(encoding='utf-8'))
    pruned = copy.deepcopy(data)
    pruned['version'] = 77

    for c in pruned.get('cards', []):
        cid = c.get('id')
        if cid == 'rsi-channel-local-dependency-decouple':
            # LOO demotion: caused 2D (stage,channel) race rejections on ar16 and 32k token truncation on ag32.
            c['knowledge_status'] = 'archived'
            c['archived_reason'] = (
                'LOO_demoted: induced duplicate/unordered 2D (stage,channel) races on AllReduce '
                'and >32k token truncation when stacked on n=32.'
            )
        elif cid == 'rsi-intragroup-fan-replace-rd':
            # Narrow to non-multi-rail AllGather so it does not collide with multi-rail three-phase card or AllReduce.
            c['operations'] = ['allgather']
            preds = dict(c.get('task_predicates') or {})
            preds['has_multi_rail'] = False
            c['task_predicates'] = preds
            c['misuse'] = list(c.get('misuse') or []) + [
                'Do NOT apply to AllReduce or multi-rail topologies (handled by dedicated multi-rail card).'
            ]
        elif cid == 'rsi-three-phase-fan-pair-fan-latency':
            # Narrow to AllGather based on ar16 hard-negative rejections.
            c['operations'] = ['allgather']
            c['misuse'] = list(c.get('misuse') or []) + [
                'Do NOT apply to AllReduce where scatter/gather fan-out violates two-phase reduction conservation.'
            ]
        elif cid == 'rsi-rail-parallel-start-mincut':
            # Add compact macro guidance to prevent 32k output truncation on n>=32.
            c['mechanism'] = (
                (c.get('mechanism') or '').rstrip()
                + ' Keep schedule representation compact using structured macros or minimal channels so '
                  'large-scale (n>=32) JSON emission stays concise and never truncates.'
            )

    PRUNED_DIR.mkdir(parents=True, exist_ok=True)
    PRUNED_KB.write_text(json.dumps(pruned, ensure_ascii=False, indent=2), encoding='utf-8')
    active = [c for c in pruned['cards'] if c.get('knowledge_status') == 'active']
    assert len(active) == 5, f'Expected 5 active cards, got {len(active)}'
    return pruned, active


def main():
    parser = argparse.ArgumentParser(description='Paired kimi-k3 A/B re-test with LOO-pruned 5-card KB (v77)')
    parser.add_argument('--base-url', default=os.getenv('LLM_BASE_URL', 'https://api.moonshot.cn/v1'))
    parser.add_argument('--model', default=os.getenv('LLM_MODEL', 'kimi-k3'))
    parser.add_argument('--key-env', default='LLM_API_KEY')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--launch', action='store_true')
    args = parser.parse_args()

    _, active = build_pruned_kb()
    print(f'Built LOO-pruned KB v77 at {PRUNED_KB} with {len(active)} active cards:', flush=True)
    for c in active:
        print(f'  ACTIVE: {c["id"]} | ops={c.get("operations")} | pred={c.get("task_predicates")}', flush=True)

    # 4 tasks x 3 reps x 2 arms = 24 runs (re-test ag16, ag32, ag512 + add ar8m for bandwidth-dominated AR)
    tasks = [
        ('ag16',  16, 'allgather', 16),
        ('ag32',  32, 'allgather', 64),
        ('ag512', 16, 'allgather', 512),
        ('ar8m',  16, 'allreduce', 8192),
    ]
    print('\nCard matching preview on 4 re-test tasks:', flush=True)
    for name, n, op, kb_size in tasks:
        t = make_task(op, n, kb_size * 1024, 'rail_optimized', pieces=1, scenario_name='degraded')
        matched = [c['id'] for c in active if card_matches_task(c, t)]
        print(f'  {name:6s} (n={n:2d}, {op:9s}, {kb_size:3d}KiB) -> {matched}', flush=True)

    # Also verify ar16 zero-collision
    t_ar16 = make_task('allreduce', 16, 32 * 1024, 'rail_optimized', pieces=1, scenario_name='degraded')
    print(f'  ar16   (n=16, allreduce,  32KiB) -> {[c["id"] for c in active if card_matches_task(c, t_ar16)]} (zero collision)', flush=True)

    jobs = [
        (f'{x[0]}-r{rep}', x[1], x[2], x[3], arm)
        for rep in range(1, 4)
        for i, x in enumerate(tasks)
        for arm in (['off', 'on'] if (i + rep) % 2 == 0 else ['on', 'off'])
    ]
    if not args.launch:
        print(f'\nDRY RUN OK: model={args.model} base={args.base_url} workers={args.workers} jobs={len(jobs)}', flush=True)
        return

    if not os.getenv(args.key_env):
        parser.error('Missing ' + args.key_env)

    out = ROOT / 'runs' / time.strftime('paired-v77-pruned-%Y%m%d-%H%M%S')
    out.mkdir(parents=True, exist_ok=True)
    kb_snap = out / 'frozen_v77.json'
    kb_snap.write_bytes(PRUNED_KB.read_bytes())
    (out / 'config.json').write_text(json.dumps(vars(args), indent=2), encoding='utf-8')
    print(f'\nOUT_DIR={out}', flush=True)
    print(f'MODEL={args.model} SHA256={hashlib.sha256(kb_snap.read_bytes()).hexdigest()} JOBS={len(jobs)}', flush=True)

    def _run(job):
        name, n, op, kb_size, arm = job
        folder = out / f'{name}-{arm}'
        print(f'start {folder.name} {time.ctime()}', flush=True)
        try:
            t = make_task(op, n, kb_size * 1024, 'rail_optimized', pieces=1, scenario_name='degraded')
            providers = {
                r: RoleChatProvider(args.base_url, args.model, args.key_env, timeout=600, max_completion_tokens=32768)
                for r in ROLES
            }
            z = search(
                ROOT, os.environ.get('SIMAI_ROOT', './third_party/SimAI'), t, providers, folder,
                rounds=3, evaluation='native', timeout=180,
                max_model_calls=36, max_wall_seconds=10800,
                max_simulations=3, max_replans=0,
                rsi_kb_path=kb_snap if arm == 'on' else None,
                rsi_allowed_statuses=('active',),
            )
            print(
                f'end {folder.name} stop={z.get("stop_reason")} out={z.get("outcome")} '
                f'sp={round(z.get("speedup_vs_baseline") or 1.0, 3)}x valid={z.get("generated_valid_candidates")} '
                f'rsi={z.get("rsi_knowledge_used")}',
                flush=True,
            )
        except Exception as exc:
            print(f'error {folder.name} {type(exc).__name__}: {exc}', flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(_run, jobs))
    print(f'ALL FINISHED {time.ctime()}', flush=True)


if __name__ == '__main__':
    main()
