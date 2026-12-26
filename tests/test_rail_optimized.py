import unittest

from bench.bounds import compute_bounds
from bench.dag import audit_plan, decode, make_task, ring_candidate
from bench.rsi_knowledge import retrieve, task_features, validate_predicates
from bench.topology import KINDS, create, from_description, scenario


class RailOptimizedTests(unittest.TestCase):
    def test_create_and_degraded_scenario(self):
        self.assertIn('rail_optimized', KINDS)
        t = create('rail_optimized', n=8, bw=100)
        self.assertEqual(t['gpus_per_node'], 4)
        self.assertEqual(t['num_nodes'], 2)
        self.assertEqual(t['intra_bw_gbps'], 400)

        deg = scenario(t, 'degraded')
        self.assertEqual(deg['scenario'], 'degraded')
        self.assertEqual(deg['events'][0]['type'], 'rail_bandwidth')
        self.assertEqual(deg['events'][0]['rail_id'], 0)

    def test_task_features_and_predicates_for_multi_rail(self):
        task = make_task('allgather', 16, 262144, 'rail_optimized', 2, scenario_name='degraded')
        feats = task_features(task)
        self.assertTrue(feats['has_multi_rail'])
        self.assertEqual(feats['intra_inter_bw_ratio'], 16.0)  # 400 / 25
        self.assertEqual(feats['rail_asymmetry_ratio'], 4.0)   # 100 / 25

        pred = {'has_multi_rail': True, 'rail_asymmetry_ratio': {'$gte': 2.0}}
        self.assertEqual(validate_predicates(pred), [])
        card = {
            'id': 'rail-pxn-test',
            'category': 'experimental_experience',
            'knowledge_status': 'active',
            'operations': ['allgather'],
            'roles': ['planner'],
            'dimensions': ['heterogeneity'],
            'task_predicates': pred,
            'mechanism': 'Detour degraded rail traffic via intra-node NVLink.',
            'conditions': ['rail_optimized degraded'],
            'tradeoffs': ['extra intra-node hop'],
            'misuse': ['do not use when all rails symmetric'],
        }
        ret = retrieve([card], task, 'planner', allowed_statuses=('active',))
        self.assertEqual(len(ret['selected']), 1)
        self.assertEqual(ret['selected'][0]['card']['id'], 'rail-pxn-test')

    def test_bounds_and_audit_plan_compatibility(self):
        task = make_task('allreduce', 8, 65536, 'rail_optimized', 2, scenario_name='degraded')
        topo = from_description(task['topology'])
        bounds = compute_bounds(task, topo)
        self.assertGreater(bounds['theoretical_lower_bound_ns'], 0)
        plan = decode(__import__('json').dumps(ring_candidate(task)), task)
        checked = audit_plan(plan, task, topo)
        self.assertTrue(checked['valid'])


if __name__ == '__main__':
    unittest.main()
