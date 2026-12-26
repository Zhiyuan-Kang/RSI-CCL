import json
import pathlib
import unittest
from unittest.mock import patch
from bench.multi_agent import RoleChatProvider
from bench.rsi_distiller import DistillerAgent, SkepticAgent, _invoke_provider

ROOT = pathlib.Path(__file__).resolve().parents[1]

class RealProviderAdapterTests(unittest.TestCase):
    def test_role_provider_uses_actual_propose_interface(self):
        provider = RoleChatProvider.__new__(RoleChatProvider)
        response = ('{"proposals": []}', {'usage': {}})
        with patch.object(provider, 'propose', return_value=response) as propose:
            self.assertEqual(DistillerAgent(ROOT, provider=provider).distill([])['proposals'], [])
            messages = propose.call_args.args[0]
            self.assertEqual([m['role'] for m in messages], ['system', 'user'])
            self.assertEqual(json.loads(messages[1]['content'])['phase'], 'distill')

    def test_skeptic_real_provider_keeps_context_isolation(self):
        provider = RoleChatProvider.__new__(RoleChatProvider)
        response = ('{"static_warnings": [], "conflict_card_ids": [], "memorization_risk": "low", "adversarial_cases": []}', {})
        card = {'id': 'test', 'category': 'experimental_experience',
                'operations': ['allgather'], 'roles': ['planner'],
                'mechanism': 'test', 'task_predicates': {}, 'secret_reasoning': 'hidden'}
        with patch.object(provider, 'propose', return_value=response) as propose:
            SkepticAgent(ROOT, provider=provider).review(card)
            payload = json.loads(propose.call_args.args[0][1]['content'])
            self.assertEqual(set(payload), {'candidate_card', 'active_cards'})
            self.assertNotIn('secret_reasoning', payload['candidate_card'])

    def test_unsupported_adapter_fails_explicitly(self):
        with self.assertRaises(TypeError):
            _invoke_provider(object(), 'system', {})
