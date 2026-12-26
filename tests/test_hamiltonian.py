"""Independent decomposition and symbolic scheduling regression checks."""
import copy
import unittest

from bench.hamiltonian import (check_cycles, synthesize_cycles,
                               parallel_allgather, direct_parallel_allgather)
from bench.topology import create
from bench.verify import validate


class HamiltonianTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Prime-size step cycles give a solver-independent test fixture.
        cls.n = 5
        cls.cycles = [[i * step % 5 for i in range(5)] for step in range(1, 5)]
        cls.topology = create("fullmesh", 5)

    def test_complete_directed_decomposition(self):
        self.assertTrue(check_cycles(self.cycles, 5)["valid"])

    def test_repeated_cycle_rejected(self):
        cycles = copy.deepcopy(self.cycles)
        cycles[1] = cycles[0][:]
        self.assertFalse(check_cycles(cycles, 5)["valid"])

    def test_repeated_vertex_rejected(self):
        cycles = copy.deepcopy(self.cycles)
        cycles[0][-1] = cycles[0][0]
        self.assertFalse(check_cycles(cycles, 5)["valid"])

    def test_striped_allgather_and_full_link_coverage(self):
        plan = parallel_allgather(self.cycles, 5, 4096)
        self.assertTrue(validate(plan, self.topology)["valid"])
        self.assertEqual(len(plan["stages"]), 4)
        for stage in plan["stages"]:
            self.assertEqual({(f["src"], f["dst"]) for f in stage},
                             {(s, d) for s in range(5) for d in range(5) if s != d})
            self.assertEqual(len(stage), 20)
        self.assertEqual(sum(f["bytes"] for st in plan["stages"] for f in st),
                         5 * 4 * 4096)

    def test_dropped_stripe_rejected(self):
        plan = parallel_allgather(self.cycles, 5, 4096)
        plan["stages"][0].pop()
        self.assertFalse(validate(plan, self.topology)["valid"])

    def test_nondivisible_bytes_rejected(self):
        with self.assertRaises(ValueError):
            parallel_allgather(self.cycles, 5, 4097)

    def test_direct_parallel_control(self):
        plan = direct_parallel_allgather(5, 4096)
        self.assertTrue(validate(plan, self.topology)["valid"])
        self.assertEqual(len(plan["stages"]), 1)

    def test_small_cp_sat_instance(self):
        cycles, record = synthesize_cycles(5, 10)
        self.assertIsNotNone(cycles, record)
        self.assertTrue(check_cycles(cycles, 5)["valid"])

    def test_exceptional_sizes_rejected(self):
        for n in [4, 6]:
            with self.assertRaises(ValueError):
                synthesize_cycles(n)


if __name__ == "__main__":
    unittest.main()
