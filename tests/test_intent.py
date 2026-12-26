import unittest
from bench.intent import translate
from bench.topology import create
from bench.verify import validate


def dsl(edges):
    return "\n".join(f"instr {i}: D({o}): G({s}) => G({d})"
                     for i, (o, s, d) in enumerate(edges))


class IntentTests(unittest.TestCase):
    def test_order_does_not_imply_dependencies(self):
        edges = [(o, (o+h)%4, (o+h+1)%4) for o in range(4) for h in range(3)]
        plan, report = translate(dsl(list(reversed(edges))), 4, 1024)
        self.assertEqual(len(report["levels"]), 3)
        self.assertTrue(validate(plan, create("fullmesh", 4))["valid"])
        self.assertEqual(sum(f["bytes"] for s in plan["stages"] for f in s), 12288)

    def test_incomplete_and_malformed(self):
        for text in ["", "instr 0: D(0): G(0) => G(9)", "arbitrary Python"]:
            with self.assertRaises(ValueError):
                translate(text, 4, 1024)

    def test_dependency_cycle(self):
        edges = [(o, next(s for s in range(4) if s not in (o, d)), d)
                 for o in range(4) for d in range(4) if d != o]
        with self.assertRaisesRegex(ValueError, "dependencies"):
            translate(dsl(edges), 4, 1024)

    def test_duplicate_reception(self):
        edges = [(o, o, d) for o in range(4) for d in range(4) if d != o]
        edges[-1] = edges[0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            translate(dsl(edges), 4, 1024)
