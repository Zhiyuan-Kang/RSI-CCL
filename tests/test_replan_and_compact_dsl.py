import copy
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from bench.algorithms import generate
from bench.dag import (
    audit_plan,
    decode,
    from_legacy,
    make_task,
    physical_edge_load_projection,
    ring_candidate,
    static_diagnostics,
)
from bench.multi_agent import (
    ROLES,
    OfflineRoles,
    check_role,
    schedule_hash,
    search,
)
from bench.topology import from_description

ROOT = pathlib.Path(__file__).resolve().parents[1]


class ScriptedRole(OfflineRoles):
    def __init__(self, role, values):
        super().__init__(role)
        self.values = list(values)
        self.contexts = []

    def propose(self, messages):
        self.contexts.append(json.loads(messages[-1]["content"]))
        item = self.values.pop(0)
        if isinstance(item, Exception):
            raise item
        raw = json.dumps(item, ensure_ascii=False)
        return raw, {"provider": "test_fixture", "role": self.role, "content": raw,
                     "usage": {"prompt_tokens": 10, "completion_tokens": 12}}


class CompactDslAndMacrosTests(unittest.TestCase):
    def test_compact_chunks_matches_explicit_allreduce_ring(self):
        task = make_task("allreduce", 8, 8192, "leaf_spine")
        explicit = ring_candidate(task)
        compact = copy.deepcopy(explicit)
        for st in compact["stages"]:
            for tr in st["transfers"]:
                tr["chunks"] = list(tr.pop("data").keys())
        plan_explicit = decode(json.dumps(explicit), task)
        plan_compact = decode(json.dumps(compact), task)
        self.assertEqual(schedule_hash(plan_explicit), schedule_hash(plan_compact))
        self.assertTrue(audit_plan(plan_compact, task)["valid"])

    def test_compact_chunks_rejects_unheld_chunk_and_dual_keys(self):
        task = make_task("allgather", 4, 1024, "fullmesh")
        bad_unheld = {
            "name": "bad-unheld",
            "rationale": "test",
            "stages": [{"stage": 0, "dependonstage": [], "transfers": [
                {"src": 0, "dst": 1, "chunks": ["2:0"], "merge": False}
            ]}],
        }
        with self.assertRaisesRegex(ValueError, "cannot infer contributors"):
            decode(json.dumps(bad_unheld), task)

        bad_both = {
            "name": "bad-both",
            "rationale": "test",
            "stages": [{"stage": 0, "dependonstage": [], "transfers": [
                {"src": 0, "dst": 1, "chunks": ["0:0"], "data": {"0:0": [0]}, "merge": False}
            ]}],
        }
        with self.assertRaisesRegex(ValueError, "transfer fields"):
            decode(json.dumps(bad_both), task)

    def test_macro_ring_pipeline_2ch_weighted_allreduce_n16(self):
        task = make_task("allreduce", 16, 16 * 4096, "leaf_spine", scenario_name="degraded")
        cand = {
            "name": "macro-2ch-ring-ar-16",
            "rationale": "条件：16节点降速leaf-spine；预期：双通道非均匀分片环形归约；代价：双倍QP；知识：无",
            "channels": 2,
            "partition": {
                "chunk_weights": [1] * 4 + [2] * 12,
                "piece_weights": [3, 1],
            },
            "macros": [
                {"op_macro": "ring_pipeline", "order": list(range(16)), "phase": "allreduce",
                 "channel": 0, "start_stage": 0, "slices": [0]},
                {"op_macro": "ring_pipeline", "order": list(reversed(range(16))), "phase": "allreduce",
                 "channel": 1, "start_stage": 0, "slices": [1]},
            ],
        }
        plan = decode(json.dumps(cand), task)
        self.assertTrue(audit_plan(plan, task)["valid"])
        self.assertEqual(plan["channels"], 2)
        self.assertEqual(len(plan["stages"]), 2 * 2 * 15)

    def test_macro_tree_reduce_and_broadcast_allreduce(self):
        task = make_task("allreduce", 8, 8192, "leaf_spine")
        edges = [[0, 1], [0, 2], [1, 3], [1, 4], [2, 5], [2, 6], [3, 7]]
        cand = {
            "name": "macro-tree-ar",
            "rationale": "tree reduce then broadcast",
            "macros": [
                {"op_macro": "tree_reduce", "edges": edges, "start_stage": 0},
                {"op_macro": "tree_broadcast", "edges": edges, "start_stage": 3, "dependonstage": [2]},
            ],
        }
        plan = decode(json.dumps(cand), task)
        self.assertTrue(audit_plan(plan, task)["valid"])
        self.assertEqual(len(plan["stages"]), 6)

    def test_macro_recursive_doubling_and_direct_exchange(self):
        task_ag = make_task("allgather", 8, 4096, "fullmesh")
        cand_rd = {
            "name": "macro-rd-ag",
            "rationale": "recursive doubling allgather",
            "macros": [
                {"op_macro": "recursive_doubling", "ranks": list(range(8)), "phase": "allgather"}
            ],
        }
        plan_rd = decode(json.dumps(cand_rd), task_ag)
        self.assertTrue(audit_plan(plan_rd, task_ag)["valid"])
        self.assertEqual(len(plan_rd["stages"]), 3)

        cand_dir = {
            "name": "macro-direct-ag",
            "rationale": "staggered direct allgather",
            "macros": [
                {"op_macro": "direct_exchange", "ranks": list(range(8)), "staggered": True}
            ],
        }
        plan_dir = decode(json.dumps(cand_dir), task_ag)
        self.assertTrue(audit_plan(plan_dir, task_ag)["valid"])
        self.assertEqual(len(plan_dir["stages"]), 7)

    def test_macro_mixed_with_explicit_stages_and_collision_rejected(self):
        task = make_task("allreduce", 4, 4096, "fullmesh")
        # Macro does reduce_scatter (stages 0,1,2); explicit stages do allgather (stages 3,4,5)
        explicit_ag = []
        for step in range(3):
            st = 3 + step
            transfers = [
                {"src": r, "dst": (r + 1) % 4, "chunks": [str((r - step) % 4)], "merge": False}
                for r in range(4)
            ]
            explicit_ag.append({"stage": st, "dependonstage": [st - 1], "transfers": transfers})
        cand = {
            "name": "hybrid-macro-explicit",
            "rationale": "macro RS + explicit AG",
            "macros": [{"op_macro": "ring_pipeline", "order": [0, 1, 2, 3], "phase": "reduce_scatter"}],
            "stages": explicit_ag,
        }
        plan = decode(json.dumps(cand), task)
        self.assertTrue(audit_plan(plan, task)["valid"])

        # Duplicate stage ID collision must be rejected
        bad = copy.deepcopy(cand)
        bad["stages"][0]["stage"] = 0
        with self.assertRaises(ValueError):
            decode(json.dumps(bad), task)


class PhysicalEdgeProjectionTests(unittest.TestCase):
    def test_degraded_leaf_spine_edge_projection_ecmp_and_contention(self):
        task = make_task("allgather", 8, 1_000_000, "leaf_spine", scenario_name="degraded")
        topo = from_description(task["topology"])
        cand = {
            "name": "bidir-2ch-ag",
            "rationale": "2-channel ring over degraded leaf_spine",
            "channels": 2,
            "partition": {"piece_weights": [1, 1]},
            "macros": [
                {"op_macro": "ring_pipeline", "order": list(range(8)), "phase": "allgather",
                 "channel": 0, "start_stage": 0, "slices": [0]},
                {"op_macro": "ring_pipeline", "order": list(reversed(range(8))), "phase": "allgather",
                 "channel": 1, "start_stage": 0, "slices": [1]},
            ],
        }
        plan = decode(json.dumps(cand), task)
        diag = static_diagnostics(plan, topo)
        self.assertIn("physical_edge_projection", diag)

        proj = physical_edge_load_projection(plan, topo, measured_duration_ns=500_000)
        self.assertGreater(proj["total_active_directed_edges"], 0)
        self.assertTrue(proj["hotspot_summary"])
        degraded_edges = [e for e in proj["top_edges"] if e["degraded"]]
        self.assertTrue(degraded_edges, "expected degraded 25Gbps uplink edges in top hotspots")
        top_deg = degraded_edges[0]
        self.assertEqual(top_deg["bw_gbps"], 25)
        # 2 spines => ECMP expected is half of worst-case on fabric uplinks
        self.assertGreater(top_deg["worst_case_bytes"], top_deg["expected_bytes"])
        self.assertEqual(top_deg["contending_channels"], [0, 1])
        self.assertTrue(top_deg["multi_channel_contention"])
        self.assertIn("expected_share_of_measured", top_deg)
        self.assertGreater(top_deg["expected_share_of_measured"], 0)


class ReplanMechanismTests(unittest.TestCase):
    def _task(self):
        return make_task("allgather", 4, 1024, "leaf_spine", scenario_name="degraded")

    def _direct_cand(self, name="direct-fast"):
        return {
            "name": name,
            "rationale": "fast direct",
            "macros": [{"op_macro": "direct_exchange", "ranks": [0, 1, 2, 3], "staggered": False}],
        }

    def _ring_cand(self, name="ring-slow"):
        return {
            "name": name,
            "rationale": "ring",
            "macros": [{"op_macro": "ring_pipeline", "order": [0, 1, 2, 3], "phase": "allgather"}],
        }

    def test_check_role_replan_contracts(self):
        props = [{"id": "p1", "family": "ring", "rationale": "r", "applicability": "a", "risks": [], "parameters": {}}]
        check_role("chief", {"action": "replan", "reason": "need new family", "proposal_id": None}, props)
        with self.assertRaises(ValueError):
            check_role("chief", {"action": "replan", "reason": "bad", "proposal_id": "p1"}, props)
        check_role("auditor", {"assessment": "ok", "bottlenecks": [], "recommendation": "replan"})
        with self.assertRaisesRegex(ValueError, "collides with existing proposal"):
            check_role("planner", {"proposals": props}, existing_proposal_ids=["p1"])

    def test_replan_blocked_by_hard_gate_on_single_syntax_error(self):
        providers = {r: OfflineRoles(r) for r in ROLES}
        providers["generator"] = ScriptedRole("generator", [{"name": "bad", "rationale": "", "stages": []}])
        providers["auditor"] = ScriptedRole("auditor", [
            {"assessment": "syntax error", "bottlenecks": [], "recommendation": "replan"}
        ])
        providers["chief"] = ScriptedRole("chief", [
            {"action": "pivot", "reason": "select", "proposal_id": "ring"},
            {"action": "replan", "reason": "premature replan", "proposal_id": None},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            res = search(ROOT, "unused", self._task(), providers, pathlib.Path(tmp) / "run", rounds=3)
        self.assertEqual(res["stop_reason"], "runtime_error")
        self.assertIn("replan disallowed by hard gate", res["error"])
        self.assertEqual(res["replans_used"], 0)

    def test_replan_blocked_when_remaining_rounds_lt_1_and_allowed_at_rounds_2(self):
        from bench.multi_agent import _replan_gate
        gate0 = _replan_gate(
            history=[{"feedback": {"proposal_id": "p1", "status": "semantic_valid"}}],
            proposals=[{"id": "p1"}], replans_used=0, max_replans=1, remaining_rounds=0,
            remaining_model_calls=6, evaluation="semantic", baseline_result=None, best_result=None, bounds={}
        )
        self.assertFalse(gate0["allowed"])
        self.assertTrue(any("insufficient_remaining_rounds" in r for r in gate0["blocked_reasons"]))

        # Under unified rounds=2, max_simulations=2, max_replans=1: after round 0 remaining_rounds == 1 => replan works!
        providers = {r: OfflineRoles(r) for r in ROLES}
        providers["planner"] = ScriptedRole("planner", [
            {"proposals": [{"id": "p1", "family": "ring", "rationale": "init", "applicability": "init", "risks": [], "parameters": {}}]},
            {"proposals": [{"id": "p2", "family": "direct", "rationale": "new", "applicability": "new", "risks": [], "parameters": {}}]},
        ])
        providers["generator"] = ScriptedRole("generator", [self._ring_cand(), self._direct_cand()])
        providers["auditor"] = ScriptedRole("auditor", [
            {"assessment": "need replan", "bottlenecks": [], "recommendation": "replan"},
            {"assessment": "ok", "bottlenecks": [], "recommendation": "stop"},
        ])
        providers["chief"] = ScriptedRole("chief", [
            {"action": "pivot", "reason": "select", "proposal_id": "p1"},
            {"action": "replan", "reason": "switch after round 0", "proposal_id": None},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            res = search(ROOT, "unused", self._task(), providers, pathlib.Path(tmp) / "run",
                         rounds=2, max_simulations=2, max_replans=1, evaluation="semantic")
        self.assertIsNone(res["error"])
        self.assertEqual(res["replans_used"], 1)
        self.assertEqual(res["rounds_completed"], 2)

    def test_replan_triggers_and_improves_native_single_new_proposal(self):
        providers = {r: OfflineRoles(r) for r in ROLES}
        providers["planner"] = ScriptedRole("planner", [
            {"proposals": [{"id": "p1-ring", "family": "ring", "rationale": "init",
                            "applicability": "init", "risks": ["slow"], "parameters": {}}]},
            {"proposals": [{"id": "p2-direct", "family": "direct", "rationale": "avoid degraded hops",
                            "applicability": "degraded", "risks": ["qps"], "parameters": {}}]},
        ])
        providers["generator"] = ScriptedRole("generator", [
            self._ring_cand("r0-ring"),
            self._direct_cand("r1-direct"),
        ])
        providers["auditor"] = ScriptedRole("auditor", [
            {"assessment": "measured ring hits degraded uplink",
             "bottlenecks": [{"stage": 0, "evidence": "degraded 25Gbps edge", "suggestion": "switch family"}],
             "recommendation": "replan"},
            {"assessment": "direct improved significantly", "bottlenecks": [], "recommendation": "stop"},
        ])
        providers["chief"] = ScriptedRole("chief", [
            {"action": "pivot", "reason": "initial pick", "proposal_id": "p1-ring"},
            {"action": "replan", "reason": "ring plateaued on degraded uplink", "proposal_id": None},
            {"action": "stop", "reason": "achieved speedup", "proposal_id": None},
        ])
        # 6 baseline sims (100..150ns, best baseline=100ns) + 1 search sim for p2-direct (40ns; p1-ring is cached from baseline)
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "run"
            with patch("bench.dag_backend.run_native_dag", side_effect=[
                    {"status": "completed", "duration_ns": ns} for ns in (120, 100, 110, 130, 140, 150, 40)]), \
                 patch("bench.dag_backend.audit_dag_replay", return_value={"valid": True, "errors": []}):
                res = search(ROOT, "unused", self._task(), providers, out,
                             rounds=3, evaluation="native", max_replans=1)
            self.assertEqual(res["replans_used"], 1)
            self.assertEqual(res["stop_reason"], "chief_stop")
            self.assertEqual(res["best"]["duration_ns"], 40)
            self.assertAlmostEqual(res["speedup_vs_baseline"], 2.5)
            # Verify planner received concise replan_brief with forbidden IDs & hotspots
            replan_ctx = providers["planner"].contexts[1]
            self.assertEqual(replan_ctx["phase"], "replan")
            brief = replan_ctx["replan_brief"]
            self.assertEqual(brief["forbidden_proposal_ids"], ["p1-ring"])
            self.assertTrue(brief["tried_proposals"][0]["top_physical_edge_hotspots"])
            self.assertTrue((out / "round-000" / "replan_brief.json").is_file())
            self.assertTrue((out / "round-000" / "replan_proposals.json").is_file())

    def test_replan_with_multiple_new_proposals_invokes_select_replan(self):
        providers = {r: OfflineRoles(r) for r in ROLES}
        providers["planner"] = ScriptedRole("planner", [
            {"proposals": [{"id": "p1", "family": "ring", "rationale": "init",
                            "applicability": "init", "risks": [], "parameters": {}}]},
            {"proposals": [
                {"id": "p2a", "family": "tree", "rationale": "a", "applicability": "a", "risks": [], "parameters": {}},
                {"id": "p2b", "family": "direct", "rationale": "b", "applicability": "b", "risks": [], "parameters": {}},
            ]},
        ])
        providers["generator"] = ScriptedRole("generator", [self._ring_cand(), self._direct_cand()])
        providers["auditor"] = ScriptedRole("auditor", [
            {"assessment": "replan needed", "bottlenecks": [], "recommendation": "replan"},
            {"assessment": "done", "bottlenecks": [], "recommendation": "stop"},
        ])
        providers["chief"] = ScriptedRole("chief", [
            {"action": "pivot", "reason": "init", "proposal_id": "p1"},
            {"action": "replan", "reason": "try new family", "proposal_id": None},
            {"action": "pivot", "reason": "pick p2b", "proposal_id": "p2b"},
            {"action": "stop", "reason": "done", "proposal_id": None},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            out = pathlib.Path(tmp) / "run"
            res = search(ROOT, "unused", self._task(), providers, out, rounds=3, evaluation="semantic")
            self.assertEqual(res["replans_used"], 1)
            self.assertEqual(res["stop_reason"], "chief_stop")
            self.assertEqual(providers["chief"].contexts[2]["phase"], "select_replan")
            self.assertEqual(providers["generator"].contexts[1]["proposal"]["id"], "p2b")
            self.assertTrue((out / "round-000" / "replan_selection.json").is_file())

    def test_repeated_contract_failure_unlocks_replan_gate(self):
        providers = {r: OfflineRoles(r) for r in ROLES}
        bad = {"name": "bad", "rationale": "broken", "stages": []}
        providers["planner"] = ScriptedRole("planner", [
            {"proposals": [{"id": "p1", "family": "custom", "rationale": "init",
                            "applicability": "init", "risks": [], "parameters": {}}]},
            {"proposals": [{"id": "p2", "family": "ring", "rationale": "fallback",
                            "applicability": "safe", "risks": [], "parameters": {}}]},
        ])
        providers["generator"] = ScriptedRole("generator", [bad, bad, self._ring_cand()])
        providers["auditor"] = ScriptedRole("auditor", [
            {"assessment": "fail 1", "bottlenecks": [], "recommendation": "refine"},
            {"assessment": "fail 2", "bottlenecks": [], "recommendation": "replan"},
            {"assessment": "valid", "bottlenecks": [], "recommendation": "stop"},
        ])
        providers["chief"] = ScriptedRole("chief", [
            {"action": "pivot", "reason": "init", "proposal_id": "p1"},
            {"action": "refine", "reason": "retry", "proposal_id": "p1"},
            {"action": "replan", "reason": "2 consecutive contract rejections", "proposal_id": None},
            {"action": "stop", "reason": "done", "proposal_id": None},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            res = search(ROOT, "unused", self._task(), providers, pathlib.Path(tmp) / "run",
                         rounds=4, evaluation="semantic")
        self.assertEqual(res["replans_used"], 1)
        self.assertEqual(res["generated_valid_candidates"], 1)
        self.assertIn("repeated_contract_failure", providers["chief"].contexts[2]["replan_status"]["trigger_hints"])


if __name__ == "__main__":
    unittest.main()
