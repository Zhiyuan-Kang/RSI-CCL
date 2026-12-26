import json
import pathlib
import tempfile
import unittest

from bench.baselines import FAMILIES, BaselineEvaluationError, fixed_plan, select_baseline
from bench.dag import make_task, decode, from_legacy, audit_plan
from bench.topology import create
from bench.verify import validate


class BaselineTests(unittest.TestCase):
    def test_fixed_families_obey_piece_contract_and_exact_provenance(self):
        for op, families in FAMILIES.items():
            for n in (2, 3, 4, 5, 8, 16):
                for pieces in (1, 2, 3):
                    task = make_task(op, n, 3072*n, 'fullmesh', pieces)
                    for family in families:
                        with self.subTest(op=op, n=n, pieces=pieces, family=family):
                            if n & (n-1) and family in ('recursive_doubling', 'halving_doubling'):
                                with self.assertRaises(ValueError): fixed_plan(task, family)
                                continue
                            old = fixed_plan(task, family)
                            if op == 'allgather' or pieces == 1:
                                self.assertTrue(validate(old, create('fullmesh', n))['valid'])
                            plan = decode(json.dumps(from_legacy(old)), task)
                            self.assertTrue(audit_plan(plan, task)['valid'])
                            self.assertEqual(plan['atom_bytes'], task['input_bytes_per_rank']//
                                             (pieces*(n if op == 'allreduce' else 1)))

    def select(self, assess, n=4):
        task = make_task('allreduce', n, 3072*n, 'fullmesh', 2)
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp)/'baseline'
            selected, plan, rows = select_baseline(task, folder, assess)
            self.assertEqual(json.loads((folder/'plan.json').read_text()), plan)
            selection = json.loads((folder/'selection.json').read_text())
            return selected, rows, selection

    def test_hd_can_win_and_all_results_are_retained(self):
        times = dict(ring=100, tree=60, recursive_doubling=80, halving_doubling=40)
        selected, rows, selection = self.select(lambda p, f: dict(status='completed', duration_ns=times[p['algorithm']]))
        self.assertEqual(selected['name'], 'halving_doubling')
        self.assertEqual(len(rows), 4)
        self.assertTrue(selection['performance_ranked'])

    def test_non_power_of_two_explicitly_skips_hd_and_rd(self):
        selected, rows, _ = self.select(lambda p, f: dict(status='completed', duration_ns=10), n=5)
        self.assertEqual([r['name'] for r in rows if r['status']=='unsupported'],
                         ['recursive_doubling', 'halving_doubling'])
        self.assertEqual(selected['name'], 'ring')

    def test_failed_ring_does_not_prevent_other_families_winning(self):
        def assess(plan, folder):
            if plan['algorithm']=='ring': raise BaselineEvaluationError('audit failed')
            return dict(status='completed', duration_ns=20)
        selected, rows, selection = self.select(assess)
        self.assertEqual(selected['name'], 'tree')
        self.assertEqual(rows[0]['status'], 'evaluation_error')
        self.assertFalse(selection['all_applicable_completed'])

    def test_semantic_mode_never_claims_fastest(self):
        _, _, selection = self.select(lambda p, f: dict(status='semantic_valid', duration_ns=None))
        self.assertFalse(selection['performance_ranked'])
        self.assertEqual(selection['selection_status'], 'semantic_only_unranked')

    def test_all_failed_and_nonfinite_results_cannot_select_baseline(self):
        for duration in (0, -1, float('nan'), float('inf')):
            with self.assertRaisesRegex(RuntimeError, 'no valid'):
                self.select(lambda p, f: dict(status='completed', duration_ns=duration))

    def test_budget_interruption_does_not_select_partial_pool(self):
        from bench.multi_agent import BudgetExhausted
        def assess(plan, folder): raise BudgetExhausted('wall_time_budget')
        with self.assertRaises(BudgetExhausted): self.select(assess)


if __name__ == '__main__':
    unittest.main()
