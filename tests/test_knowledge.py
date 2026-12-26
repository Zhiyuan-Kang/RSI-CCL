import copy
import json
import pathlib
import tempfile
import unittest

from bench.dag import make_task
from bench.knowledge import load_for_task

ROOT = pathlib.Path(__file__).resolve().parents[1]


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.library = json.loads((ROOT/'knowledge/collective_algorithms.json').read_text())

    def test_all_table_rows_covered_once_and_operator_specific(self):
        rows = [a for a in self.library['algorithms'] if a.get('survey_conditions', {}).get('table') == 2]
        self.assertEqual(sorted(a['survey_conditions']['table_row'] for a in rows), list(range(1, 33)))
        self.assertEqual(len({a['id'] for a in self.library['algorithms']}), 42)
        coverage = json.loads((ROOT/'knowledge/sources/xccl-survey-2023-coverage.json').read_text())
        self.assertEqual({r['entry_id'] for r in coverage['table_rows']}, {a['id'] for a in rows})
        by_id = {a['id']: a for a in rows}
        self.assertEqual(by_id['xccl2023_msccl_alltoall_twostep']['operations'], ['alltoall'])
        self.assertEqual(by_id['xccl2023_classic_binary_blocks']['operations'], ['reduce', 'allreduce'])

    def test_source_pages_and_thresholds_preserved(self):
        by_id={a['id']:a for a in self.library['algorithms']}
        for row in by_id.values():
            if row.get('survey_conditions', {}).get('table') == 2:
                self.assertIn(9, row['survey_conditions']['pdf_pages'])
                self.assertTrue(row['survey_conditions']['numerical_thresholds_are_examples'])
        entry=by_id['xccl2023_classic_reducescatter_pairwise']
        self.assertIn('>= 512 KB', entry['survey_conditions']['reported_suitability'])
        self.assertIn('>= 512 B', entry['survey_conditions']['reported_suitability'])
        self.assertIn('source_discrepancy', by_id['xccl2023_classic_broadcast_binomial'])
        self.assertIn('source_discrepancy', by_id['xccl2023_msccl_allreduce_allpairs'])

    def test_runtime_selection_does_not_enable_other_operators(self):
        for op in ['allgather', 'allreduce']:
            selected=load_for_task(ROOT, make_task(op, 4, 4096, 'fullmesh', 2))
            self.assertTrue(selected['algorithms'])
            self.assertTrue(selected['design_patterns'])
            self.assertTrue(all(op in a['operations'] for a in selected['algorithms']))
            self.assertTrue(all(op in a['operations'] for a in selected['design_patterns']))
            self.assertNotIn('xccl2023_msccl_alltoall_twostep', selected['selection']['algorithm_ids'])
            self.assertIn('xccl_survey_2023', selected['source_registry'])
            self.assertIsNotNone(selected['cost_models'])

    def test_pdf_hash_prevents_silent_source_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);(root/'knowledge').mkdir()
            library=copy.deepcopy(self.library)
            source=library['source_registry']['xccl_survey_2023']
            source['local_pdf']='knowledge/test.pdf'
            (root/'knowledge/test.pdf').write_bytes(b'changed source')
            (root/'knowledge/collective_algorithms.json').write_text(json.dumps(library))
            with self.assertRaisesRegex(ValueError, 'source hash mismatch'):
                load_for_task(root, {'op':'allgather'})

    def test_duplicate_entries_fail_before_model_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp);(root/'knowledge').mkdir()
            library=copy.deepcopy(self.library);library['algorithms'].append(library['algorithms'][0])
            (root/'knowledge/collective_algorithms.json').write_text(json.dumps(library))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                load_for_task(root, {'op':'allreduce'})


if __name__ == '__main__':
    unittest.main()
