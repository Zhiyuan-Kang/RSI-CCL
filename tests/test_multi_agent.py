import copy
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from bench.algorithms import generate
from bench.dag import from_legacy, make_task
from bench.multi_agent import (ROLES, OfflineRoles, RoleChatProvider, check_role,
                               search, strict_json)

ROOT = pathlib.Path(__file__).resolve().parents[1]


class Scripted(OfflineRoles):
    def __init__(self, role, values):
        super().__init__(role)
        self.values = list(values)
        self.contexts = []

    def propose(self, messages):
        self.contexts.append(json.loads(messages[-1]["content"]))
        item = self.values.pop(0)
        if isinstance(item, Exception):
            raise item
        raw = json.dumps(item)
        return raw, {"provider": "test_fixture", "content": raw,
                     "usage": {"prompt_tokens": 5, "completion_tokens": 7}}


class MultiAgentTests(unittest.TestCase):
    def providers(self):
        return {r: OfflineRoles(r) for r in ROLES}

    def run_search(self, providers=None, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "run"
            result = search(ROOT, "unused", make_task("allgather", 4, 1024, "fullmesh"),
                            providers or self.providers(), out, **kw)
            state = json.loads((out / "execution-state.json").read_text())
            history = json.loads((out / "history.json").read_text()) if (out / "history.json").exists() else []
            return result, state, history

    def test_real_four_role_dispatch_fresh_context_and_cache(self):
        result, state, history = self.run_search(rounds=2)
        self.assertEqual(result["candidate_statuses"], ["cached"])
        self.assertEqual(result["stop_reason"], "chief_stop")
        self.assertIsNone(result["best"])
        self.assertFalse(result["performance_ranked"])
        self.assertEqual([x["role"] for x in state["events"] if x["kind"] == "role_started"],
                         ["planner", "chief", "generator", "auditor", "chief"])
        self.assertIn("review", history[0])

    def test_allreduce_fixture_validates(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = search(ROOT, "unused", make_task("allreduce", 4, 1024, "fullmesh"),
                            self.providers(), pathlib.Path(tmp)/"run", rounds=1)
        self.assertEqual(result["generated_valid_candidates"], 1)
        self.assertEqual(result["simulations"], 0)

    def test_invalid_candidate_feedback_reaches_repair(self):
        providers = self.providers()
        good = from_legacy(generate("allgather", "ring", 4, 1024))
        bad = copy.deepcopy(good)
        bad["stages"][1]["dependonstage"] = []
        providers["generator"] = Scripted("generator", [bad, good])
        providers["chief"] = Scripted("chief", [
            {"action": "pivot", "reason": "initial", "proposal_id": "ring"},
            {"action": "refine", "reason": "repair dependencies", "proposal_id": "ring"}])
        result, _, history = self.run_search(providers, rounds=2)
        self.assertEqual(result["candidate_statuses"], ["rejected", "cached"])
        self.assertEqual(providers["generator"].contexts[1]["previous"]["feedback"]["status"], "rejected")
        self.assertIsNotNone(history[0]["candidate"])

    def test_auditor_cannot_override_invalid_candidate(self):
        providers = self.providers()
        providers["generator"] = Scripted("generator", [{"name": "incomplete", "rationale": "", "stages": []}])
        providers["auditor"] = Scripted("auditor", [{"assessment": "looks great", "bottlenecks": [], "recommendation": "stop"}])
        result, _, _ = self.run_search(providers, rounds=1)
        self.assertEqual(result["candidate_statuses"], ["rejected"])
        self.assertEqual(result["generated_valid_candidates"], 0)
        self.assertIsNotNone(result["first_valid"])

    def test_budget_keeps_baseline_and_does_not_dispatch_extra(self):
        result, state, _ = self.run_search(max_model_calls=1)
        self.assertEqual(result["stop_reason"], "model_call_budget")
        self.assertEqual(result["model_calls"], 1)
        self.assertIsNotNone(result["first_valid"])
        self.assertEqual(result["outcome"], "baseline_only")

    def test_role_failure_preserves_baseline_and_records_error(self):
        providers = self.providers()
        providers["planner"] = Scripted("planner", [RuntimeError("test unavailable")])
        result, state, _ = self.run_search(providers)
        self.assertEqual(result["stop_reason"], "runtime_error")
        self.assertIsNotNone(result["first_valid"])
        self.assertTrue(any(e["kind"] == "role_failed" for e in state["events"]))

    def test_unknown_chief_selection_rejected(self):
        providers = self.providers()
        providers["chief"] = Scripted("chief", [{"action": "pivot", "reason": "x", "proposal_id": "invented"}])
        result, _, _ = self.run_search(providers)
        self.assertEqual(result["stop_reason"], "runtime_error")
        self.assertEqual(result["rounds_completed"], 0)

    def test_native_scores_only_after_audit_and_keep_best(self):
        providers = self.providers()
        candidate = {"name": "direct", "rationale": "test", "stages": [{"stage": 0, "dependonstage": [],
                     "transfers": [{"src": o, "dst": d, "data": {f"{o}:0": [o]}, "merge": False}
                                   for o in range(4) for d in range(4) if d != o]}]}
        providers["generator"] = Scripted("generator", [candidate])
        with patch("bench.dag_backend.run_native_dag", side_effect=[
            {"status": "completed", "duration_ns": ns} for ns in (100, 60, 80, 90, 95, 110, 50)]), \
             patch("bench.dag_backend.audit_dag_replay", side_effect=[
                 *[{"valid": True, "errors": []} for _ in range(6)],
                 {"valid": False, "errors": ["dependency violation"]}]):
            result, _, _ = self.run_search(providers, rounds=1, evaluation="native")
        self.assertEqual(result["best"]["duration_ns"], 60)
        self.assertEqual(result["baseline"]["name"], "tree")
        self.assertEqual(result["speedup_vs_baseline"], 1)
        self.assertAlmostEqual(result["speedup_vs_ring"], 100/60)
        self.assertEqual(result["candidate_statuses"], ["evaluation_error"])
        self.assertEqual(result["simulations"], 7)
        self.assertEqual(result["baseline_simulations"], 6)
        self.assertEqual(result["search_simulations"], 1)

    def test_json_and_role_contracts(self):
        for raw in ['{"a":1,"a":2}', '{"a":NaN}', '```json\n{}\n```']:
            with self.assertRaises(ValueError):
                strict_json(raw)
        with self.assertRaises(ValueError):
            check_role("chief", {"action": "stop", "reason": "x", "proposal_id": "ring"})

    def test_non_ring_baseline_is_cached_without_spending_search_budget(self):
        providers = self.providers()
        providers['generator'] = Scripted('generator', [from_legacy(generate('allgather', 'recursive_doubling', 4, 1024))])
        with patch('bench.dag_backend.run_native_dag', return_value={'status': 'completed', 'duration_ns': 100}) as native, \
             patch('bench.dag_backend.audit_dag_replay', return_value={'valid': True, 'errors': []}):
            result, _, history = self.run_search(providers, rounds=1, evaluation='native', max_simulations=0)
        self.assertEqual(native.call_count, 6)
        self.assertEqual(result['search_simulations'], 0)
        self.assertEqual(history[0]['feedback']['status'], 'cached')
        self.assertEqual(history[0]['feedback']['cached_from'], 'baseline/recursive_doubling')

    def test_generated_improvement_uses_best_baseline_as_denominator(self):
        providers = self.providers()
        providers['generator'] = Scripted('generator', [{'name': 'parallel-direct', 'rationale': 'fixture',
            'stages': [{'stage': 0, 'dependonstage': [], 'transfers': [
                {'src': o, 'dst': d, 'data': {f'{o}:0': [o]}, 'merge': False}
                for o in range(4) for d in range(4) if o != d]}]}])
        with patch('bench.dag_backend.run_native_dag', side_effect=[
                {'status': 'completed', 'duration_ns': t} for t in (100, 60, 80, 90, 95, 110, 30)]), \
             patch('bench.dag_backend.audit_dag_replay', return_value={'valid': True, 'errors': []}):
            result, _, _ = self.run_search(providers, rounds=1, evaluation='native', max_simulations=1)
        self.assertEqual(result['baseline']['name'], 'tree')
        self.assertEqual(result['best']['duration_ns'], 30)
        self.assertEqual(result['speedup_vs_baseline'], 2)
        self.assertEqual(result['search_simulations'], 1)

    def test_knowledge_conditions_and_actual_prompt_files(self):
        library = json.loads((ROOT/"knowledge/collective_algorithms.json").read_text())
        self.assertGreaterEqual(len(library["algorithms"]), 8)
        for row in library["algorithms"]:
            self.assertTrue(row["conditions"]["favorable"])
            self.assertTrue(row["conditions"]["unfavorable"])
            self.assertTrue(row["sources"])
        for role in ROLES:
            self.assertTrue((ROOT/"agent_roles"/(role+".md")).is_file())


if __name__ == "__main__":
    unittest.main()
