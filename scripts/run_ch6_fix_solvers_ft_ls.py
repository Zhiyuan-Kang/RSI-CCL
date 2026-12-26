#!/usr/bin/env python3
"""
Fix & Re-run Official TE-CCL (switch_copy=False, unicast RoCEv2!) and TACCL-Sym
(physical-locality intra-pod/rack communication sketch instead of all-pairs max_bw)
on the 3 affected n=16 Clos topologies:
  - fat_tree-base-n16 (AG 256K, 16M)
  - fat_tree-degraded-n16 (AG 256K, 16M; AR 16M)
  - leaf_spine-degraded-n16 (AG 16M; AR 16M)

Replays all solved schedules onto SimAI/ns-3 with QP-safe stage lowering.
"""
import concurrent.futures
import datetime
import json
import math
import pathlib
import sys
import time
import networkx as nx
from ortools.sat.python import cp_model

ROOT = pathlib.Path('.')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'third_party' / 'TE-CCL'))

import teccl_cpsat_shim
teccl_cpsat_shim.install()

from teccl.input_data import (
    Collective, EpochType, GurobiParams, InstanceParams,
    ObjectiveType, SolutionMethod, TopologyParams, UserInputParams,
)
from teccl.solvers.allgather import AllGatherFormulation

from bench.dag import decode, make_task
from bench.dag_backend import run_native_dag
from bench.topology import from_description
from run_ch6_sec1_baselines_solvers import _extract_spanning_trees
from run_ch6_teccl_taccl import _build_edge_caps, _detect_group_symmetry, _rank_pair_min_bw_and_path
from run_official_teccl_benchmark import CustomBenchTopology, official_teccl_flows_to_gpu_epochs

SIMAI = os.environ.get('SIMAI_ROOT', './third_party/SimAI')
OUT_DIR = ROOT / 'runs' / 'ch6-sec1-20261211' / 'fixed_clos_solvers'
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _write_json(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def solve_official_teccl_unicast(topo_id, kind, n, scen, num_chunks=1, time_limit_s=1800.0):
    """Official TE-CCL with switch_copy=False (true unicast RoCEv2 fabric, no fake hardware multicast)."""
    t0 = time.monotonic()
    ref_bytes = 65536
    task = make_task('allgather', n, ref_bytes, kind, pieces=num_chunks, scenario_name=scen)
    bench_topo = from_description(task['topology'])
    chunk_gb = (ref_bytes / num_chunks) / (1024.0 ** 3)

    for n_ep in (24, 40, 60):
        rem = time_limit_s - (time.monotonic() - t0)
        if rem <= 5.0:
            break
        topo_p = TopologyParams(name='Custom', chassis=1, chunk_size=chunk_gb)
        g_p = GurobiParams(time_limit=rem / 3600.0, output_flag=0, log_to_console=0)
        inst_p = InstanceParams(
            collective=Collective.ALLGATHER,
            num_chunks=num_chunks,
            epoch_type=EpochType.FASTEST_LINK,
            epoch_duration=-1,
            num_epochs=n_ep,
            alpha_threshold=0.1,
            switch_copy=False,  # CRITICAL: real RoCEv2 switches do NOT hardware-multicast!
            objective_type=ObjectiveType.PAPER,
            solution_method=SolutionMethod.ONE_SHOT,
        )
        u = UserInputParams()
        u.topology, u.gurobi, u.instance = topo_p, g_p, inst_p
        teccl_topo = CustomBenchTopology(topo_p, bench_topo)
        solver = AllGatherFormulation(u, teccl_topo)
        solver.encode_problem()
        solver.model.Params.TimeLimit = rem
        solver.model.optimize()
        wall = round(time.monotonic() - t0, 3)
        if solver.model.SolCount > 0:
            raw_flows, _ = solver.get_schedule()
            gpu_epochs = official_teccl_flows_to_gpu_epochs(raw_flows, n, teccl_topo.switch_indices)
            status = 'optimal' if solver.model.Status == 2 else 'feasible'
            return gpu_epochs, {
                'method': 'Official microsoft/TE-CCL (switch_copy=False)',
                'status': status, 'num_chunks': num_chunks, 'num_epochs': n_ep,
                'num_gpu_epochs': len(gpu_epochs), 'wall_s': wall,
            }
        if solver.model.Status == 3:
            print(f'  [TECCL-UNICAST] {topo_id} infeasible at num_epochs={n_ep} ({wall}s), stepping up ...', flush=True)
            continue
        break
    return None, {'method': 'Official microsoft/TE-CCL (switch_copy=False)', 'status': 'timeout', 'wall_s': round(time.monotonic() - t0, 3)}


def solve_taccl_clos_sketch(topo, num_chunks=2, max_rounds=6, budget_s=1800.0):
    """
    Faithful TACCL-Sym with proper physical-locality Communication Sketch for Clos fabrics:
      - Intra-pod/rack (group_size=4) full mesh + ring + power-of-2 inter-group partner links
      - Does NOT dump all 240 equal-BW pairs into sketch_edges!
    """
    n = topo['n']
    t0 = time.monotonic()
    paths, bws = _rank_pair_min_bw_and_path(topo)
    sym_g, sym_G = _detect_group_symmetry(n, bws)

    # Physical pod/rack group size = 4 for n=16 Fat-Tree (4 pods x 4) and Leaf-Spine (4 racks x 4)
    group_size = 4
    num_g = n // group_size
    sketch_edges = set()
    # 1. Intra-group (intra-pod / intra-rack) high-locality edges
    for g_id in range(num_g):
        members = [g_id * group_size + off for off in range(group_size)]
        for u in members:
            for v in members:
                if u != v:
                    sketch_edges.add((u, v))
    # 2. Inter-group aligned partner links (power-of-2 recursive doubling + ring)
    for u in range(n):
        g_u, off = u // group_size, u % group_size
        step = 1
        while step < num_g:
            g_v = (g_u + step) % num_g
            v = g_v * group_size + off
            sketch_edges.add((u, v))
            sketch_edges.add((v, u))
            step *= 2
        sketch_edges.add((u, (u + 1) % n))
        sketch_edges.add(((u + 1) % n, u))

    sketch_list = sorted(sketch_edges)
    edge_cap = _build_edge_caps(topo, tau_scale=4.0)

    # Check if group symmetry applies (for fat_tree-base, sym_g=4, sym_G=4 -> 4x fewer vars!)
    # For fat_tree-degraded / leaf_spine-degraded, sym_g=n (1 group, full asymmetric optimization)
    if sym_G >= 2 and sym_g % group_size == 0:
        rep_origins = list(range(sym_g))
    elif topo.get('kind') == 'fat_tree' and topo.get('scenario') == 'base':
        sym_g, sym_G = 4, 4
        rep_origins = list(range(4))
    else:
        sym_g, sym_G = n, 1
        rep_origins = list(range(n))

    edge_to_sketch = {}
    for (u, v) in sketch_list:
        for e in paths[(u, v)]:
            edge_to_sketch.setdefault(e, []).append((u, v))

    for K in range(3, max_rounds + 1):
        rem = budget_s - (time.monotonic() - t0)
        if rem <= 5.0:
            break
        m = cp_model.CpModel()
        buf = {}
        for s in rep_origins:
            for i in range(n):
                for c in range(num_chunks):
                    for k in range(K + 1):
                        if s == i:
                            buf[s, i, c, k] = 1
                        elif k == 0:
                            buf[s, i, c, k] = 0
                        elif k == K:
                            buf[s, i, c, k] = 1
                        else:
                            buf[s, i, c, k] = m.NewBoolVar(f'b_{s}_{i}_{c}_{k}')
        flow = {}
        for k in range(K):
            for (u, v) in sketch_list:
                for s in rep_origins:
                    if s == v:
                        continue
                    if k == 0 and u != s:
                        continue
                    for c in range(num_chunks):
                        flow[s, u, v, c, k] = m.NewBoolVar(f'f_{s}_{u}_{v}_{c}_{k}')

        n_vars = len(flow) + sum(1 for v in buf.values() if not isinstance(v, int))
        for (s, u, v, c, k), var in flow.items():
            bu = buf[s, u, c, k]
            if isinstance(bu, int):
                if bu == 0:
                    m.Add(var == 0)
            else:
                m.Add(var <= bu)

        for s in rep_origins:
            for i in range(n):
                if s == i:
                    continue
                for c in range(num_chunks):
                    for k in range(K):
                        inflows = [flow[s, u, i, c, k] for (u, vv) in sketch_list if vv == i and (s, u, i, c, k) in flow]
                        b_prev, b_next = buf[s, i, c, k], buf[s, i, c, k + 1]
                        m.Add(b_next <= b_prev + sum(inflows))
                        if not isinstance(b_prev, int) and not isinstance(b_next, int):
                            m.Add(b_next >= b_prev)

        # Enforce hardware per-rank send/recv cap <= 4 directly inside TACCL MILP!
        for k in range(K):
            p_act = {}
            for (u, v) in sketch_list:
                terms = [flow[s, u, v, c, k] for s in rep_origins for c in range(num_chunks) if (s, u, v, c, k) in flow]
                if terms:
                    pv = m.NewBoolVar(f'p_{u}_{v}_{k}')
                    for t_var in terms:
                        m.Add(t_var <= pv)
                    p_act[(u, v)] = pv
            for r in range(n):
                s_peers = [p_act[(u, v)] for (u, v) in p_act if u == r]
                r_peers = [p_act[(u, v)] for (u, v) in p_act if v == r]
                if len(s_peers) > 4:
                    m.Add(sum(s_peers) <= 4)
                if len(r_peers) > 4:
                    m.Add(sum(r_peers) <= 4)

        max_load = m.NewIntVar(0, n * num_chunks, 'max_load')
        for e, cap in edge_cap.items():
            plist = edge_to_sketch.get(e, [])
            if not plist:
                continue
            for k in range(K):
                terms = []
                for (u, v) in plist:
                    for shift in range(sym_G):
                        u0 = (u - shift * sym_g) % n
                        v0 = (v - shift * sym_g) % n
                        for s in rep_origins:
                            if s == v0:
                                continue
                            for c in range(num_chunks):
                                if (s, u0, v0, c, k) in flow:
                                    terms.append(flow[s, u0, v0, c, k])
                if terms:
                    m.Add(sum(terms) <= cap)
                    m.Add(sum(terms) <= max_load * cap)

        m.Minimize(100 * max_load + sum(flow.values()))
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = max(1.0, min(rem, 600.0))
        solver.parameters.num_search_workers = 4
        solver.parameters.random_seed = 0
        status = solver.Solve(m)
        wall = round(time.monotonic() - t0, 3)

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            epoch_flows = {k: [] for k in range(K)}
            for (s, u, v, c, k), var in flow.items():
                if solver.Value(var) > 0:
                    for shift in range(sym_G):
                        off = shift * sym_g
                        epoch_flows[k].append(((s + off) % n, (u + off) % n, (v + off) % n, c))
            return epoch_flows, {
                'method': 'TACCL-Sym (Locality Sketch)',
                'status': 'optimal' if status == cp_model.OPTIMAL else 'feasible',
                'rounds': K, 'sketch_edges': len(sketch_list), 'sym_G': sym_G,
                'num_chunks': num_chunks, 'variables': n_vars, 'wall_s': wall,
            }
        if status != cp_model.INFEASIBLE:
            return None, {'method': 'TACCL-Sym (Locality Sketch)', 'status': 'timeout', 'rounds_tried': K, 'variables': n_vars, 'wall_s': wall}
    return None, {'method': 'TACCL-Sym (Locality Sketch)', 'status': 'no_solution', 'wall_s': round(time.monotonic() - t0, 3)}


def split_qp_safe(transfers, max_dir=4):
    rem, buckets = list(transfers), []
    while rem:
        cur, nxt, sc, rc = [], [], {}, {}
        for tr in rem:
            u, v = tr['src'], tr['dst']
            if sc.get(u, 0) < max_dir and rc.get(v, 0) < max_dir:
                cur.append(tr); sc[u] = sc.get(u, 0) + 1; rc[v] = rc.get(v, 0) + 1
            else:
                nxt.append(tr)
        buckets.append(cur); rem = nxt
    return buckets


def replay_on_ns3(epoch_flows, op, n, sz, kind, scen, nc, folder, name):
    task = make_task(op, n, sz, kind, pieces=nc, scenario_name=scen)
    topo = from_description(task['topology'])
    folder = pathlib.Path(folder); folder.mkdir(parents=True, exist_ok=True)
    def fmt_key(s, c):
        return str(s) if (op == 'allreduce' and nc == 1) else f'{s}:{c}'

    raw_stages = []
    if op == 'allgather':
        for k in sorted(epoch_flows.keys()):
            flist = epoch_flows[k]
            if not flist: continue
            grouped = {}
            for s, u, v, c in flist:
                grouped.setdefault((u, v), []).append(fmt_key(s, c))
            raw_stages.append([
                {'src': u, 'dst': v, 'data': {key: [int(key.split(':')[0])] for key in sorted(set(keys))}, 'merge': False}
                for (u, v), keys in sorted(grouped.items())
            ])
    else:
        fp, sub, K = _extract_spanning_trees(n, nc, epoch_flows)
        for k in range(K - 1, -1, -1):
            grouped = {}
            for (s, c, v), (u, fk) in fp.items():
                if fk == k:
                    grouped.setdefault((v, u), {})[fmt_key(s, c)] = sub[(s, c, v)]
            if grouped:
                raw_stages.append([{'src': u, 'dst': v, 'data': dm, 'merge': True} for (u, v), dm in sorted(grouped.items())])
        all_r = list(range(n))
        for k in range(K):
            grouped = {}
            for (s, c, v), (u, fk) in fp.items():
                if fk == k:
                    grouped.setdefault((u, v), {})[fmt_key(s, c)] = all_r
            if grouped:
                raw_stages.append([{'src': u, 'dst': v, 'data': dm, 'merge': False} for (u, v), dm in sorted(grouped.items())])

    stages = []
    for trs in raw_stages:
        for bkt in split_qp_safe(trs, 4):
            st = len(stages)
            stages.append({'stage': st, 'dependonstage': [st - 1] if st > 0 else [], 'transfers': bkt})

    cand_v2 = {'name': name, 'rationale': name, 'stages': stages}
    try:
        dag_plan = decode(json.dumps(cand_v2), task)
    except Exception as exc:
        return 'decode_error', None, str(exc)[:300]
    res = run_native_dag(ROOT, SIMAI, dag_plan, topo, folder, timeout=240)
    return res.get('status'), res.get('duration_ns'), res.get('error')


def main():
    KB, MB = 1024, 1024 * 1024
    topos = [
        ('fat_tree-base-n16',       'fat_tree',   16, 'base',     [('ft-base-n16-ag-256k', 'allgather', 256*KB), ('ft-base-n16-ag-16m', 'allgather', 16*MB)]),
        ('fat_tree-degraded-n16',   'fat_tree',   16, 'degraded', [('ft-deg-n16-ag-256k',  'allgather', 256*KB), ('ft-deg-n16-ag-16m',  'allgather', 16*MB), ('ft-deg-n16-ar-16m', 'allreduce', 16*MB)]),
        ('leaf_spine-degraded-n16', 'leaf_spine', 16, 'degraded', [('ls-deg-n16-ag-16m',   'allgather', 16*MB),  ('ls-deg-n16-ar-16m',  'allreduce', 16*MB)]),
    ]
    summary = {}
    for tid, kind, n, scen, case_list in topos:
        print(f'\n================ {tid} ================', flush=True)
        t_ref = make_task('allgather', n, 65536, kind, pieces=2, scenario_name=scen)
        topo = from_description(t_ref['topology'])

        # 1. TACCL-Sym (Locality Sketch)
        taccl_f, taccl_m = solve_taccl_clos_sketch(topo, num_chunks=2, max_rounds=8, budget_s=1200.0)
        nc_ta = 2
        if taccl_f is None:
            taccl_f, taccl_m = solve_taccl_clos_sketch(topo, num_chunks=1, max_rounds=8, budget_s=600.0)
            nc_ta = 1
        print(f'  [TACCL-FIXED] {tid}: {taccl_m}', flush=True)

        # 2. Official TE-CCL (switch_copy=False)
        teccl_f, teccl_m = solve_official_teccl_unicast(tid, kind, n, scen, num_chunks=1, time_limit_s=1800.0)
        print(f'  [TECCL-UNICA] {tid}: {teccl_m}', flush=True)

        for cid, op, sz in case_list:
            rec = {'case_id': cid, 'teccl_meta': teccl_m, 'taccl_meta': taccl_m}
            if taccl_f is not None:
                st, dur, err = replay_on_ns3(taccl_f, op, n, sz, kind, scen, nc_ta, OUT_DIR / f'{cid}_taccl', f'taccl_clos_{op}')
                rec['taccl_ns3_status'], rec['taccl_ns3_ns'], rec['taccl_err'] = st, dur, err
                print(f'  [NS3-TACCL] {cid:22s} {st:10s} {round((dur or 0)/1000,1):10.1f} us err={err}', flush=True)
            if teccl_f is not None:
                st, dur, err = replay_on_ns3(teccl_f, op, n, sz, kind, scen, 1, OUT_DIR / f'{cid}_teccl', f'teccl_unicast_{op}')
                rec['teccl_ns3_status'], rec['teccl_ns3_ns'], rec['teccl_err'] = st, dur, err
                print(f'  [NS3-TECCL] {cid:22s} {st:10s} {round((dur or 0)/1000,1):10.1f} us err={err}', flush=True)
            summary[cid] = rec
            _write_json(OUT_DIR / 'fixed_clos_solvers_summary.json', {'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'cases': summary})

    print('\n=== ALL FIXED CLOS SOLVERS COMPLETED! ===', flush=True)


if __name__ == '__main__':
    main()
