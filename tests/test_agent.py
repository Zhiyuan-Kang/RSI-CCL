import json
import os
import unittest
import urllib.error
from unittest.mock import patch
from bench.agent import (ChatProvider, OfflineProvider, check_contract,
                         decode_candidate, plan_hash, task_spec)
from bench.algorithms import generate


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.task = task_spec(4, 1024, "fullmesh")
        self.edges = [[o, o, d] for o in range(4) for d in range(4) if o != d]

    def raw(self, edges=None, **extra):
        return json.dumps(dict(name="direct", rationale="test",
                               transfers=self.edges if edges is None else edges, **extra))

    def test_task_cannot_be_overridden_by_candidate(self):
        with self.assertRaises(ValueError):
            decode_candidate(self.raw(input_bytes=1), self.task)
        plan = generate("allgather", "ring", 4, 1024)
        plan["atom_bytes"] = 1
        with self.assertRaisesRegex(ValueError, "contract"):
            check_contract(plan, self.task)

    def test_canonical_schedule_hash_ignores_text_order(self):
        _, _, a, _ = decode_candidate(self.raw(), self.task)
        _, _, b, _ = decode_candidate(self.raw(list(reversed(self.edges))), self.task)
        self.assertEqual(plan_hash(a), plan_hash(b))

    def test_schema_and_rank_types(self):
        bad = list(self.edges)
        bad[0] = [True, 0, 1]
        for raw in [self.raw(bad), "```json\n{}\n```", "[]", self.raw([])]:
            with self.assertRaises(ValueError):
                decode_candidate(raw, self.task)

    def test_offline_repair_requires_error_feedback(self):
        provider = OfflineProvider(4)
        messages = [{"role": "user", "content": json.dumps({"history": []})}]
        raw, _ = provider.propose(messages)
        with self.assertRaisesRegex(ValueError, "dependencies"):
            decode_candidate(raw, self.task)
        with self.assertRaises(RuntimeError):
            provider.propose(messages)
        messages[-1]["content"] = json.dumps({"history": [{"status": "rejected"}]})
        raw, _ = provider.propose(messages)
        _, _, plan, _ = decode_candidate(raw, self.task)
        self.assertEqual(len(plan["stages"]), 1)

    def test_chat_http_contract_without_exposing_key(self):
        class Response:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                pass
            def read(self, limit):
                return json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode()
        with patch.dict(os.environ, {"TEST_AGENT_KEY": "fixture-secret"}):
            provider = ChatProvider("https://example.invalid/v1", "test-model", "TEST_AGENT_KEY")
        with patch("urllib.request.urlopen", return_value=Response()) as call:
            raw, _ = provider.propose([{"role": "user", "content": "test"}])
        request = call.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.invalid/v1/chat/completions")
        self.assertEqual(json.loads(request.data)["model"], "test-model")
        self.assertEqual(raw, "{}")
        self.assertNotIn("fixture-secret", json.dumps(provider.request([])))

    def test_credentials_and_endpoint_preflight(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "missing API key"):
                ChatProvider("https://example.invalid/v1", "model", "MISSING")
        for url in ["file:///tmp/x", "https://key@example.invalid/v1", "https://example.invalid/?key=x"]:
            with self.assertRaises(ValueError):
                ChatProvider(url, "model")

    def test_network_error_retains_category_without_proxy_secret(self):
        with patch.dict(os.environ, {"TEST_AGENT_KEY": "fixture-secret"}):
            provider = ChatProvider("https://example.invalid/v1", "model", "TEST_AGENT_KEY", 600)
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError(TimeoutError())):
            with self.assertRaisesRegex(RuntimeError, "connection/read timeout.*configured_timeout_s=600"):
                provider.propose([])
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("proxy-password-secret")):
            with self.assertRaises(RuntimeError) as result:
                provider.propose([])
        self.assertNotIn("proxy-password-secret", str(result.exception))

    def test_model_list_check(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self, limit): return b'{"data":[{"id":"test-model"}]}'
        with patch.dict(os.environ, {"TEST_AGENT_KEY": "fixture-secret"}):
            provider = ChatProvider("https://example.invalid/v1", "test-model", "TEST_AGENT_KEY")
        with patch("urllib.request.urlopen", return_value=Response()) as call:
            result = provider.check_models()
        self.assertTrue(result["model_listed"])
        self.assertEqual(call.call_args.args[0].get_method(), "GET")

    def test_invalid_task_sizes(self):
        for n, size in [(3, 1024), (65, 1024), (4, 0), (True, 1)]:
            with self.assertRaises(ValueError):
                task_spec(n, size, "fullmesh")

    def test_explicit_stages_change_schedule_not_payload(self):
        _, _, auto, _ = decode_candidate(self.raw(), self.task)
        staged = [e + [((e[2]-e[1]) % 4)-1] for e in self.edges]
        _, _, plan, lowering = decode_candidate(self.raw(staged), self.task)
        self.assertEqual(len(plan["stages"]), 3)
        self.assertEqual(lowering["scheduling_mode"], "explicit_stages")
        self.assertNotEqual(plan_hash(auto), plan_hash(plan))
        self.assertEqual(sum(f["bytes"] for s in plan["stages"] for f in s), 12288)
        for stage in plan["stages"]:
            self.assertEqual(len(stage), 4)

    def test_explicit_single_stage_equals_auto_cache_key(self):
        _, _, auto, _ = decode_candidate(self.raw(), self.task)
        _, _, explicit, _ = decode_candidate(self.raw([e+[0] for e in self.edges]), self.task)
        self.assertEqual(plan_hash(auto), plan_hash(explicit))

    def test_stage_type_gaps_mixed_and_limits_rejected(self):
        for value in [True, -1, 0.5, "0", None, 256]:
            with self.assertRaisesRegex(ValueError, "stage"):
                decode_candidate(self.raw([e+[value] for e in self.edges]), self.task)
        for edges in [[e+[1] for e in self.edges],
                      [self.edges[0]] + [e+[0] for e in self.edges[1:]],
                      [self.edges[0]+[0]] + [e+[2] for e in self.edges[1:]]]:
            with self.assertRaises(ValueError):
                decode_candidate(self.raw(edges), self.task)

    def test_stage_mode_contract(self):
        with self.assertRaisesRegex(ValueError, "schedule_mode"):
            decode_candidate(self.raw(), task_spec(4, 1024, "fullmesh", "explicit"))
        with self.assertRaisesRegex(ValueError, "schedule_mode"):
            decode_candidate(self.raw([e+[0] for e in self.edges]),
                             task_spec(4, 1024, "fullmesh", "auto"))

    def test_ring_explicit_dependency_and_stage_assignment_survive_sort(self):
        edges = [[o, (o+h)%4, (o+h+1)%4, h] for o in range(4) for h in range(3)]
        _, _, plan, _ = decode_candidate(self.raw(list(reversed(edges))), self.task)
        self.assertEqual(len(plan["stages"]), 3)
        for stage_id, stage in enumerate(plan["stages"]):
            self.assertEqual({(f["src"], f["dst"], next(iter(f["data"]))) for f in stage},
                             {((o+stage_id)%4, (o+stage_id+1)%4, f"{o}:0") for o in range(4)})
        with self.assertRaisesRegex(ValueError, "same-stage"):
            decode_candidate(self.raw([e[:3]+[0] for e in edges]), self.task)
        with self.assertRaisesRegex(ValueError, "before stage"):
            decode_candidate(self.raw([e[:3]+[2-e[3]] for e in edges]), self.task)
