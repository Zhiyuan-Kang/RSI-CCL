import pathlib
import unittest

from bench.rsi_distiller import DistillerAgent, SkepticAgent
from bench.rsi_knowledge import validate_predicates

ROOT = pathlib.Path(__file__).resolve().parents[1]


class _SpyProvider:
    """Records exact payload passed to Skeptic to prove strict context isolation."""
    def __init__(self, inner):
        self.inner = inner
        self.last_payload = None

    def call(self, system_prompt, payload):
        self.last_payload = payload
        return self.inner.call(system_prompt, payload)


class RSIDistillerSkepticTests(unittest.TestCase):
    def test_offline_distill_and_refine_boundary(self):
        distiller = DistillerAgent(ROOT, offline=True)
        trajs = [
            {
                'task': {'op': 'allgather', 'n': 8, 'topology': 'leaf_spine'},
                'task_features': {'heterogeneous_links': True, 'bandwidth_ratio': 2.0, 'size_regime': 'bandwidth_dominated'},
                'outcome': 'candidate_validated',
                'rejected_count': 2,
            }
        ]
        res = distiller.distill(trajs, active_cards=[], max_cards=2)
        self.assertEqual(len(res['proposals']), 2)
        for card in res['proposals']:
            self.assertEqual(card['knowledge_status'], 'candidate')
            self.assertEqual(validate_predicates(card['task_predicates']), [])

        # Hard Negative boundary narrowing
        strat = res['proposals'][0]
        ce = {'case_id': 'adv-small', 'task_features': {'size_regime': 'latency_dominated', 'bandwidth_ratio': 2.0}}
        refined = distiller.refine_boundary(strat, ce)
        self.assertEqual(validate_predicates(refined['new_predicates']), [])
        self.assertIn('size_regime', refined['new_predicates'])

    def test_skeptic_strict_context_isolation(self):
        skeptic = SkepticAgent(ROOT, offline=True)
        spy = _SpyProvider(skeptic.provider)
        skeptic.provider = spy
        card = {
            'id': 'cand-1',
            'category': 'experimental_experience',
            'operations': ['allgather'],
            'roles': ['planner'],
            'dimensions': ['heterogeneity'],
            'task_predicates': {'heterogeneous_links': True},
            'mechanism': 'Test mechanism',
            'distiller_secret_cot': 'THIS MUST NEVER LEAK TO SKEPTIC',
        }
        review = skeptic.review(card, active_cards=[])
        # Verify strict isolation: only candidate_card + active_cards, no distiller reasoning leaked
        self.assertEqual(set(spy.last_payload.keys()), {'candidate_card', 'active_cards'})
        self.assertNotIn('distiller_secret_cot', spy.last_payload['candidate_card'])
        self.assertGreaterEqual(len(review['adversarial_tasks']), 1)


if __name__ == '__main__':
    unittest.main()
