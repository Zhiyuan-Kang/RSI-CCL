import unittest
from bench.rsi_evidence import features, expectation, validate_improvement


class EvidenceTests(unittest.TestCase):
    def test_overlapping_stages_not_summed(self):
        p={'n':2,'stages':[[{'src':0,'dst':1,'bytes':8}]]*3,
           'stage_dependencies':{'0':[],'1':[],'2':[0,1]}}
        e=[dict(stage=i,event=k,time_ns=t) for i,k,t in [(0,0,6),(0,1,16),(1,0,6),(1,1,26),(2,0,32),(2,1,42)]]
        f=features(p,{'topology':{'links':[]}},e)
        self.assertEqual(f['observed_critical_path'],[1,2])
        self.assertEqual(f['critical_path_launch_ns'],12)
        self.assertEqual(f['critical_path_active_ns'],30)
        self.assertIsNone(f['cross_group_bytes'])

    def test_expectation_not_invented_for_history(self):
        self.assertFalse(expectation({'rationale':'legacy explanation'})['structured'])
        e=expectation({'rationale':'条件：慢上联；预期：减少外发；代价：增加依赖；知识：无'})
        self.assertTrue(e['structured'])
        self.assertEqual(e['source'],'model_claim')
        e=expectation({'rationale':'条件：慢上联。预期：减少外发；保持覆盖。代价：增加依赖。知识：exp-01'})
        self.assertTrue(e['structured'])
        self.assertEqual(e['expected_effect'],'减少外发；保持覆盖')

    def test_no_unsupported_promotion(self):
        fields='id status target before_version after_version change hypothesis conditions predicted_effect tradeoffs supporting_evidence counterexamples validation_plan evidence_level conclusion'.split()
        v=dict.fromkeys(fields,'')
        v.update(status='supported',evidence_level='hypothesis',supporting_evidence=[],counterexamples=[])
        with self.assertRaises(ValueError):validate_improvement(v)


if __name__=='__main__':unittest.main()
