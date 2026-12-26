import unittest
from bench.rsi_knowledge import task_features,retrieve


class KnowledgeTests(unittest.TestCase):
    def task(self):
        return {'op':'allreduce','n':4,'input_bytes_per_rank':4096,'pieces':2,
                'topology':{'kind':'fullmesh','links':[{'a':0,'b':1,'bw_gbps':100}]},'execution':{}}
    def card(self):
        return dict(id='test',category='experimental_experience',operations=['allreduce'],roles=['generator'],
            task_predicates={},dimensions=['dependency'],mechanism='test',conditions=['test'],tradeoffs=['test'],misuse=['test'],knowledge_status='candidate')
    def test_unknown_group_not_false(self):
        f=task_features(self.task());self.assertIsNone(f['has_group_boundary']);self.assertEqual(f['atom_bytes'],512)
    def test_a_b_membership_identical_b_only_adds_conditions(self):
        a=retrieve([self.card()],self.task(),'generator','mechanism')
        b=retrieve([self.card()],self.task(),'generator','conditions')
        self.assertEqual(a['selected'][0]['card']['id'],b['selected'][0]['card']['id'])
        self.assertNotIn('conditions',a['selected'][0]['card']);self.assertIn('conditions',b['selected'][0]['card'])
    def test_unknown_conditions_visible_and_wrong_operator_excluded(self):
        c=self.card();c['task_predicates']={'has_group_boundary':True}
        r=retrieve([c],self.task(),'generator');self.assertEqual(r['selected'][0]['unknown_fields'],['has_group_boundary'])
        c['operations']=['allgather'];self.assertFalse(retrieve([c],self.task(),'generator')['selected'])
    def test_route_c_same_card_content(self):
        c=self.card();b=retrieve([c],self.task(),'generator','conditions');d=retrieve([c],self.task(),'generator','retrieval')
        self.assertEqual(b['selected'][0]['card'],d['selected'][0]['card'])

    def test_shadow_card_pinned_into_top_k_when_outscored_by_specific_active_cards(self):
        t = {'op': 'allreduce', 'n': 4, 'input_bytes_per_rank': 1048576, 'pieces': 2,
             'topology': {'kind': 'fullmesh', 'links': [{'a': 0, 'b': 1, 'bw_gbps': 100}, {'a': 1, 'b': 2, 'bw_gbps': 25}]},
             'execution': {'mode': 'dependency_dag', 'launch_ns_per_stage': 6000}}
        actives = []
        for i in range(4):
            c = self.card()
            c.update(id=f'act-{i}', knowledge_status='active',
                     task_predicates={'topology_kind': 'fullmesh', 'heterogeneous_links': True, 'bandwidth_ratio': {'$gte': 2.0}},
                     utility_stats={'ema_score': 0.9 - 0.05 * i})
            actives.append(c)
        broad_shadow = self.card()
        broad_shadow.update(id='shadow-broad', knowledge_status='shadow', task_predicates={'heterogeneous_links': True})
        ret = retrieve(actives, t, 'generator', limit=4, allowed_statuses=('active',), shadow_card=broad_shadow)
        selected_ids = [item['card']['id'] for item in ret['selected']]
        self.assertEqual(len(selected_ids), 4)
        self.assertIn('shadow-broad', selected_ids)
        self.assertTrue(ret['shadow_pinned'])
        # Contradicted shadow card must still be excluded, never force-pinned
        bad_shadow = dict(broad_shadow, id='shadow-bad', task_predicates={'heterogeneous_links': False})
        ret_bad = retrieve(actives, t, 'generator', limit=4, allowed_statuses=('active',), shadow_card=bad_shadow)
        self.assertNotIn('shadow-bad', [item['card']['id'] for item in ret_bad['selected']])
        self.assertFalse(ret_bad['shadow_pinned'])

    def test_probation_card_retrieved_behind_equal_score_active_card(self):
        t = self.task()
        c_prob = dict(self.card(), id='c-prob', knowledge_status='probation', utility_stats={'ema_score': 0.28})
        c_act = dict(self.card(), id='c-act', knowledge_status='active', utility_stats={'ema_score': 0.55})
        # Online inference ('active',) excludes probation
        r_eval = retrieve([c_prob, c_act], t, 'generator', limit=4, allowed_statuses=('active',))
        self.assertEqual([x['card']['id'] for x in r_eval['selected']], ['c-act'])
        # Discovery ('active', 'probation') retrieves both, ranking active ahead on equal score
        r_disc = retrieve([c_prob, c_act], t, 'generator', limit=4, allowed_statuses=('active', 'probation'))
        self.assertEqual([x['card']['id'] for x in r_disc['selected']], ['c-act', 'c-prob'])

if __name__=='__main__':unittest.main()
