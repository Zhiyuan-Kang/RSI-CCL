import copy
import json
import pathlib
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from bench.dag_backend import audit_dag_replay, run_native_dag, write_dag_schedule


def plan():
    # Two independent roots; join waits for both. Root 0 has coalesced atoms.
    return {'execution': 'dependency_dag', 'n': 4,
            'stage_dependencies': {'0': [], '1': [], '2': [0, 1]},
            'stages': [[{'src': 0, 'dst': 1, 'bytes': 10}, {'src': 0, 'dst': 1, 'bytes': 20}],
                       [{'src': 2, 'dst': 3, 'bytes': 40}],
                       [{'src': 1, 'dst': 2, 'bytes': 50}]]}


def fixture(folder):
    (folder/'qp_map.csv').write_text('stage,src,dst,sport,bytes\n0,0,1,100,30\n1,2,3,100,40\n2,1,2,100,50\n')
    (folder/'fct_output_file.txt').write_text('0,1,100,30,6000,7000\n2,3,100,40,6000,9000\n1,2,100,50,15000,16000\n')
    (folder/'dag_stage_events.csv').write_text('stage,event,time_ns\n0,0,6000\n1,0,6000\n0,1,7000\n1,1,9000\n2,0,15000\n2,1,16000\n')
    (folder/'native_result.json').write_text(json.dumps({'status': 'completed',
        'execution': 'dependency_dag', 'launch_latency_ns': 6000,
        'completed': 3, 'expected': 3, 'duration_ns': 16000}))


class DagBackendTests(unittest.TestCase):
    def test_writer_preserves_dependencies_and_coalesces(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp)/'schedule.txt'
            result = write_dag_schedule(plan(), path)
            self.assertEqual(result['qps'], 3)
            text = path.read_text()
            self.assertIn('stage 0 -\nstage 1 -\nstage 2 0,1', text)
            self.assertIn('flow 0 0 1 30', text)

    def test_writer_rejects_bad_dependencies_and_endpoints(self):
        variants = []
        for ds in [[0], [99], [True], [1, 1]]:
            obj = plan(); obj['stage_dependencies']['0'] = ds; variants.append(obj)
        obj = plan(); obj['stage_dependencies']['0'] = [2]; variants.append(obj)
        for field, value in [('src', True), ('src', 4), ('bytes', 0), ('bytes', 2**63)]:
            obj = plan(); obj['stages'][0][0][field] = value; variants.append(obj)
        for obj in variants:
            with self.subTest(obj=obj), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):
                    write_dag_schedule(obj, pathlib.Path(tmp)/'schedule')

    def test_audit_overlapping_stages_by_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp); fixture(folder)
            result = audit_dag_replay(plan(), folder)
            self.assertTrue(result['valid'], result['errors'])
            self.assertEqual(result['qps'], 3)
            self.assertEqual(result['total_payload_bytes'], 120)

    def test_audit_rejects_early_join_even_with_forged_stage_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp); fixture(folder)
            p = folder/'fct_output_file.txt'; p.write_text(p.read_text().replace('15000', '13000'))
            p = folder/'dag_stage_events.csv'; p.write_text(p.read_text().replace('15000', '13000'))
            result = audit_dag_replay(plan(), folder)
            self.assertFalse(result['valid'])
            self.assertTrue(any('dependency completion' in e for e in result['errors']))

    def test_audit_rejects_duplicates_missing_and_extra_qps(self):
        for name, transform in [
            ('fct_output_file.txt', lambda s: s+s.splitlines()[0]+'\n'),
            ('fct_output_file.txt', lambda s: '\n'.join(s.splitlines()[1:])+'\n'),
            ('qp_map.csv', lambda s: s+'0,0,1,100,30\n'),
            ('dag_stage_events.csv', lambda s: s.replace('1,1,9000\n', '')),
            ('fct_output_file.txt', lambda s: s.replace('100,30', '100,31')),
        ]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                folder = pathlib.Path(tmp); fixture(folder)
                p = folder/name; p.write_text(transform(p.read_text()))
                self.assertFalse(audit_dag_replay(plan(), folder)['valid'])

    def test_audit_missing_native_metadata_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp); fixture(folder)
            (folder/'native_result.json').unlink()
            self.assertFalse(audit_dag_replay(plan(), folder)['valid'])

    def test_audit_missing_files_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(audit_dag_replay(plan(), pathlib.Path(tmp))['valid'])

    def test_legacy_binary_capability_cannot_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp)
            probe = subprocess.CompletedProcess([], 0, stdout='legacy', stderr='')
            with patch('bench.dag_backend.subprocess.run', return_value=probe) as run:
                result = run_native_dag(folder, folder, plan(), {}, folder/'run')
            self.assertEqual(result['status'], 'failed')
            self.assertIn('capability mismatch', result['error'])
            self.assertEqual(run.call_count, 1)
            self.assertNotIn('duration_ns', result)

    def test_completed_native_run_requires_auditable_dag_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp)/'run'
            def fake_run(command, **kwargs):
                if command[-1] == '--capabilities':
                    return subprocess.CompletedProcess(command, 0, 'BENCH_DAG_V1\n', '')
                fixture(folder)
                return subprocess.CompletedProcess(command, 0,
                    'BENCH_DAG_RESULT completed=3 expected=3 duration_ns=16000\n', '')
            with patch('bench.dag_backend.subprocess.run', side_effect=fake_run), \
                 patch('bench.dag_backend.export'), patch('bench.dag_backend.config'):
                result = run_native_dag(tmp, tmp, plan(), {}, folder)
            self.assertEqual(result['status'], 'completed')
            self.assertTrue(audit_dag_replay(plan(), folder)['valid'])

    def test_missing_dag_binary_is_explicit_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run_native_dag(tmp, tmp, plan(), {}, pathlib.Path(tmp)/'run')
            self.assertEqual(result['status'], 'failed')
            self.assertNotIn('duration_ns', result)


if __name__ == '__main__':
    unittest.main()
