import copy
import json
import pathlib
import tempfile
import unittest

from bench.dag import make_task, decode, audit_plan, ring_candidate, chunk_layout, atom_bytes
from bench.multi_agent import ROLES, OfflineRoles, search, schedule_hash


class ChunkingTests(unittest.TestCase):
    def task(self, op, pieces=2):
        return make_task(op, 4, 4096, 'fullmesh', pieces)

    def plan(self, op, parallel=False):
        task = self.task(op)
        return decode(json.dumps(ring_candidate(task, parallel)), task)

    def test_payload_preserved_for_both_ops(self):
        for op in ('allgather', 'allreduce'):
            for pieces in (1, 2, 4):
                task = self.task(op, pieces)
                plan = decode(json.dumps(ring_candidate(task)), task)
                self.assertTrue(audit_plan(plan, task)['valid'])
                self.assertEqual(plan['pieces'], pieces)
                self.assertEqual(plan['atom_bytes'], 4096//(pieces*(4 if op == 'allreduce' else 1)))
                expected = 4*3*4096 if op == 'allgather' else 2*3*4096
                self.assertEqual(sum(f['bytes'] for s in plan['stages'] for f in s), expected)

    def test_independent_pieces_have_independent_roots(self):
        for op in ('allgather', 'allreduce'):
            plan = self.plan(op, True)
            count = 3 if op == 'allgather' else 6
            self.assertEqual(plan['stage_dependencies']['0'], [])
            self.assertEqual(plan['stage_dependencies'][str(count)], [])
            self.assertTrue(audit_plan(plan, self.task(op))['valid'])

    def test_missing_piece_rejected(self):
        for op in ('allgather', 'allreduce'):
            task = self.task(op)
            c = ring_candidate(task)
            for s in c['stages']:
                for f in s['transfers']:
                    f['data'] = {k:v for k,v in f['data'].items() if not k.endswith(':1')}
                s['transfers'] = [f for f in s['transfers'] if f['data']]
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                decode(json.dumps(c), task)

    def test_wrong_piece_and_wrong_origin_cannot_forge_data(self):
        task = self.task('allgather')
        c = ring_candidate(task)
        first = c['stages'][0]['transfers'][0]
        first['data'] = {'0:2': [0]}
        with self.assertRaisesRegex(ValueError, 'chunk keys'):
            decode(json.dumps(c), task)
        first['data'] = {'0:0': [1]}
        with self.assertRaisesRegex(ValueError, 'provenance'):
            decode(json.dumps(c), task)

    def test_allreduce_each_piece_requires_exact_contributors(self):
        task = self.task('allreduce')
        c = ring_candidate(task)
        f = c['stages'][0]['transfers'][0]
        key = next(iter(f['data']))
        f['data'][key] = [f['src'], f['dst']]
        with self.assertRaises(ValueError):
            decode(json.dumps(c), task)

    def test_task_piece_count_and_divisibility(self):
        for pieces in (0, -1, True, 1.5, 65):
            with self.assertRaises(ValueError): self.task('allgather', pieces)
        for op in ('allgather', 'allreduce'):
            with self.assertRaisesRegex(ValueError, 'divisible'):
                make_task(op, 4, 4097, 'fullmesh', 2)

    def test_fixed_piece_contract_and_bytes_cannot_change(self):
        task = self.task('allreduce')
        plan = self.plan('allreduce')
        for field, value in [('pieces', 1), ('atom_bytes', 1024)]:
            bad = copy.deepcopy(plan);bad[field] = value
            self.assertFalse(audit_plan(bad, task)['valid'])
        bad = copy.deepcopy(plan);bad['stages'][0][0]['bytes'] += 1
        self.assertFalse(audit_plan(bad, task)['valid'])

    def test_coalescing_vs_separate_progress_and_hash(self):
        for op in ('allgather', 'allreduce'):
            bundled, parallel = self.plan(op), self.plan(op, True)
            self.assertEqual(sum(len(s) for s in parallel['stages']), 2*sum(len(s) for s in bundled['stages']))
            self.assertNotEqual(schedule_hash(bundled), schedule_hash(parallel))

    def test_layout_covers_rank_input_without_overlap(self):
        for op in ('allgather', 'allreduce'):
            task=self.task(op);layout=chunk_layout(task)
            count=2*(4 if op == 'allreduce' else 1)
            self.assertEqual(layout['atom_bytes']*count, task['input_bytes_per_rank'])

    def test_chunked_offline_four_role_loop(self):
        root=pathlib.Path(__file__).resolve().parents[1]
        for op in ('allgather', 'allreduce'):
            with tempfile.TemporaryDirectory() as tmp:
                folder=pathlib.Path(tmp)/'run'
                r=search(root, 'unused', self.task(op), {role:OfflineRoles(role) for role in ROLES}, folder, rounds=1)
                self.assertEqual(r['generated_valid_candidates'], 1)
                self.assertEqual(json.loads((folder/'chunk_layout.json').read_text())['pieces_per_origin' if op=='allgather' else 'pieces_per_chunk'], 2)


if __name__ == '__main__':
    unittest.main()
