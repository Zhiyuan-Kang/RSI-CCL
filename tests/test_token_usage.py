import json
import os
from pathlib import Path
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from bench.agent import ChatProvider
from bench.token_usage import Call, bind, counts, summarize


class TokenUsageTests(unittest.TestCase):
    def provider(self, folder):
        with patch.dict(os.environ, {'TEST_USAGE_KEY': 'not-a-real-key'}):
            p = ChatProvider('https://example.invalid/v1', 'fixture', 'TEST_USAGE_KEY')
        bind(p, folder, 'generator')
        return p

    def test_actual_boundary_errors_and_retries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = self.provider(root/'run/cases/task/full/attempt-01')
            envelope = {'choices':[{'message':{'content':'invalid candidate JSON'}}],
                        'usage':{'prompt_tokens':10,'completion_tokens':4,'total_tokens':14}}
            with patch.object(p, '_read', return_value=json.dumps(envelope).encode()):
                p.propose([])
            with patch.object(p, '_read', side_effect=TimeoutError()):
                with self.assertRaises(TimeoutError): p.propose([])
            # Usage still retained when the provider envelope has invalid content.
            envelope['choices'] = []
            with patch.object(p, '_read', return_value=json.dumps(envelope).encode()):
                with self.assertRaises(RuntimeError): p.propose([])
            bind(p, root/'run/cases/task/full/attempt-02', 'planner')
            envelope['choices'] = [{'message':{'content':'{}'}}]
            with patch.object(p, '_read', return_value=json.dumps(envelope).encode()): p.propose([])
            report = summarize(root)
            self.assertEqual(report['total']['calls'], 4)
            self.assertEqual(report['total']['known_total_tokens'], 42)
            self.assertIsNone(report['total']['total_tokens'])
            self.assertEqual(report['total']['missing_usage_calls'], 1)
            self.assertEqual(len(report['per_configuration']), 1)
            self.assertEqual(len(report['per_role']), 2)
            self.assertEqual(report['per_experiment'][0]['run_id'], 'run')
            self.assertEqual(summarize(root), report)

    def test_parallel_and_interrupted(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.provider(Path(tmp)/'run/cases/task/full/attempt-01')
            def invoke(_):
                c = Call(p)
                c.finish({'usage':{'prompt_tokens':1,'completion_tokens':2}}, None)
            with ThreadPoolExecutor(max_workers=8) as pool: list(pool.map(invoke, range(32)))
            Call(p)  # Simulate a killed process before finalization.
            report = summarize(tmp)
            self.assertEqual(report['total']['calls'], 33)
            self.assertEqual(report['total']['known_total_tokens'], 96)
            self.assertEqual(report['total']['pending_or_interrupted_calls'], 1)

    def test_missing_partial_and_zero(self):
        self.assertFalse(counts(None)['usage_available'])
        self.assertIsNone(counts({'usage':{'prompt_tokens':False}})['input_tokens'])
        self.assertTrue(counts({'usage':{'prompt_tokens':0,'completion_tokens':0}})['usage_available'])
        self.assertEqual(counts({'usage':{'input_tokens':5,'output_tokens':7}})['total_tokens'], 12)
        self.assertIsNone(counts({'usage':{'prompt_tokens':5}})['total_tokens'])


if __name__ == '__main__': unittest.main()
