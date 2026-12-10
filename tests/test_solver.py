"""Tests for the cvrp engine. No instance files are needed (instances are generated in memory).

Run:  .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import os
import random
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cvrp.distance import distance_matrix, euc2d, route_distance  # noqa: E402
from cvrp.parser import VRPFormatError, parse_vrp, parse_vrp_bytes, parse_vrp_file, parse_vrp_text  # noqa: E402
from cvrp.solve import DEFAULT_BENCHMARK, NO_SOLUTION_MSG, Scenario, solve  # noqa: E402
from cvrp.validate import validate_solution  # noqa: E402

# Hand-checked instance: non-contiguous IDs, depot is node 7 (not node 1), mixed tabs/spaces.
#   depot 7 at (0,0); 10 at (3,4); 20 at (6,8); 30 at (-3,4); 40 at (-6,8); every demand 4; capacity 8.
#   d(7,10)=d(7,30)=5, d(7,20)=d(7,40)=10, d(10,20)=d(30,40)=5, d(10,30)=6, d(20,40)=12.
#   Optimal: 7-10-20-7 (5+5+10=20) and 7-30-40-7 (20) -> total 40, 2 vehicles.
TINY = """NAME : tiny
COMMENT : hand checked
TYPE :\tCVRP
DIMENSION : 5
EDGE_WEIGHT_TYPE :\tEUC_2D
CAPACITY : 8
NODE_COORD_SECTION
10\t3\t4
 7  0   0
20\t6 8
30 -3\t4
40\t-6\t8
DEMAND_SECTION
10 4
7\t0
20 4
30 4
40\t4
DEPOT_SECTION
 7
-1
EOF
"""


def random_instance_text(n_customers=120, capacity=100, seed=1, name="rand"):
    rng = random.Random(seed)
    lines = [f"NAME : {name}", "TYPE : CVRP", f"DIMENSION : {n_customers + 1}",
             "EDGE_WEIGHT_TYPE : EUC_2D", f"CAPACITY : {capacity}", "NODE_COORD_SECTION"]
    for i in range(1, n_customers + 2):
        lines.append(f"{i}\t{rng.randint(0, 1000)}\t{rng.randint(0, 1000)}")
    lines.append("DEMAND_SECTION")
    lines.append("1 0")
    for i in range(2, n_customers + 2):
        lines.append(f"{i} {rng.randint(1, 30)}")
    lines += ["DEPOT_SECTION", "1", "-1", "EOF"]
    return "\n".join(lines) + "\n"


class TestDistance(unittest.TestCase):
    def test_rounding_formula(self):
        self.assertEqual(euc2d((0, 0), (1, 1)), 1)        # 1.414 -> 1
        self.assertEqual(euc2d((0, 0), (1, 2)), 2)        # 2.236 -> 2
        self.assertEqual(euc2d((0, 0), (2, 3)), 4)        # 3.606 -> 4
        self.assertEqual(euc2d((0, 0), (0, 2.5)), 3)      # exactly .5 rounds up
        D = distance_matrix([(0, 0), (1, 1), (1, 2), (2, 3), (0, 2.5)])
        self.assertEqual(D[0].tolist(), [0, 1, 2, 4, 3])
        self.assertEqual(D.dtype.kind, "i")

    def test_route_distance_includes_depot_legs(self):
        D = [[0, 5, 10], [5, 0, 5], [10, 5, 0]]
        self.assertEqual(route_distance([1, 2], D), 20)


class TestParser(unittest.TestCase):
    def test_tiny_parse(self):
        inst = parse_vrp_text(TINY)
        self.assertEqual(inst.depot_id, 7)
        self.assertEqual(inst.node_ids[0], 7)
        self.assertEqual(sorted(inst.customer_ids), [10, 20, 30, 40])
        self.assertEqual(inst.capacity, 8)
        self.assertEqual(inst.demands[0], 0)
        self.assertEqual(inst.total_demand, 16)

    def test_renamed_file_and_bytes(self):
        ref = parse_vrp_text(TINY)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "renamed_input.txt")
            with open(p, "wb") as f:
                f.write(TINY.encode("utf-8"))
            from_file = parse_vrp_file(p)
            from_generic = parse_vrp(p)
        from_bytes = parse_vrp_bytes(TINY.encode("utf-8"))
        from_bytes_crlf = parse_vrp(TINY.replace("\n", "\r\n").encode("utf-8"))
        for other in (from_file, from_generic, from_bytes, from_bytes_crlf):
            self.assertEqual(other.node_ids, ref.node_ids)
            self.assertEqual(other.coords, ref.coords)
            self.assertEqual(other.demands, ref.demands)
            self.assertEqual(other.capacity, ref.capacity)

    def test_errors(self):
        with self.assertRaisesRegex(VRPFormatError, "EDGE_WEIGHT_TYPE"):
            parse_vrp_text(TINY.replace("EUC_2D", "GEO"))
        with self.assertRaisesRegex(VRPFormatError, "missing section"):
            parse_vrp_text(TINY.split("DEMAND_SECTION")[0] + "DEPOT_SECTION\n7\n-1\nEOF\n")
        with self.assertRaisesRegex(VRPFormatError, "do not match"):
            parse_vrp_text(TINY.replace("40\t4\n", "41\t4\n"))
        with self.assertRaisesRegex(VRPFormatError, "exceeds vehicle capacity"):
            parse_vrp_text(TINY.replace("30 4\n", "30 9\n"))
        with self.assertRaisesRegex(VRPFormatError, "DIMENSION"):
            parse_vrp_text(TINY.replace("DIMENSION : 5", "DIMENSION : 6"))


class TestValidator(unittest.TestCase):
    def setUp(self):
        self.inst = parse_vrp_text(TINY)

    def test_valid(self):
        rep = validate_solution(self.inst, [[7, 10, 20, 7], [7, 30, 40, 7]], 40)
        self.assertTrue(rep.feasible, rep.errors)
        self.assertEqual(rep.total_distance, 40)

    def test_missing(self):
        rep = validate_solution(self.inst, [[7, 10, 20, 7], [7, 30, 7]])
        self.assertFalse(rep.feasible)
        self.assertEqual(rep.missing_customers, [40])

    def test_duplicate(self):
        rep = validate_solution(self.inst, [[7, 10, 20, 7], [7, 30, 40, 10, 7]])
        self.assertFalse(rep.feasible)
        self.assertEqual(rep.duplicate_customers, [10])

    def test_overloaded(self):
        rep = validate_solution(self.inst, [[7, 10, 20, 30, 7], [7, 40, 7]])
        self.assertFalse(rep.feasible)
        self.assertTrue(any("exceeds capacity" in e for e in rep.errors))

    def test_depot_and_ids_and_distance(self):
        self.assertFalse(validate_solution(self.inst, [[10, 20, 7], [7, 30, 40, 7]]).feasible)
        self.assertFalse(validate_solution(self.inst, [[7, 10, 7, 20, 7], [7, 30, 40, 7]]).feasible)
        self.assertFalse(validate_solution(self.inst, [[7, 10, 20, 99, 7], [7, 30, 40, 7]]).feasible)
        self.assertFalse(validate_solution(self.inst, [[7, 10, 20, 7], [7, 30, 40, 7]], 39).feasible)


class TestSolver(unittest.TestCase):
    def test_tiny_optimum(self):
        res = solve(parse_vrp_text(TINY), time_limit=2.0)
        self.assertTrue(res.feasible)
        self.assertEqual(res.total_distance, 40)
        self.assertEqual(res.vehicles, 2)
        self.assertEqual(sorted(sorted(r) for r in res.routes), [[7, 7, 10, 20], [7, 7, 30, 40]])
        self.assertEqual(res.lower_bound_vehicles, 2)

    def test_random_instance_feasible(self):
        inst = parse_vrp_text(random_instance_text(150, 100, seed=3))
        res = solve(inst, time_limit=3.0)
        self.assertTrue(res.feasible, res.validation)
        rep = validate_solution(inst, res.routes, res.total_distance)
        self.assertTrue(rep.feasible)
        self.assertLessEqual(res.total_distance, res.constructions["clarke_wright"]["distance"])
        self.assertIsNotNone(res.time_to_best)
        self.assertLessEqual(res.time_to_best, res.elapsed)

    def test_deadline_respected(self):
        inst = parse_vrp_text(random_instance_text(300, 120, seed=5))
        for limit in (0.5, 2.0):
            t = time.perf_counter()
            res = solve(inst, time_limit=limit)
            wall = time.perf_counter() - t
            self.assertLessEqual(res.elapsed, limit, f"elapsed {res.elapsed} > {limit}")
            self.assertLess(wall, limit + 1.0)
            self.assertTrue(res.feasible)

    def test_same_seed_same_result(self):
        inst = parse_vrp_text(random_instance_text(80, 90, seed=7))
        a = solve(inst, time_limit=60, seed=42, max_iterations=150)
        b = solve(inst, time_limit=60, seed=42, max_iterations=150)
        self.assertEqual(a.routes, b.routes)
        self.assertEqual(a.total_distance, b.total_distance)
        self.assertEqual(a.iterations, b.iterations)

    def test_scenario_defaults_leave_benchmark_unchanged(self):
        inst = parse_vrp_text(random_instance_text(80, 90, seed=11))
        base = solve(inst, time_limit=60, max_iterations=120)
        dflt = solve(inst, time_limit=60, max_iterations=120, scenario=Scenario())
        self.assertEqual(base.routes, dflt.routes)
        self.assertEqual(base.total_distance, dflt.total_distance)
        self.assertEqual(base.capacity, inst.capacity)
        self.assertEqual(DEFAULT_BENCHMARK.time_limit, 30.0)
        self.assertEqual(DEFAULT_BENCHMARK.seed, 42)
        self.assertTrue(DEFAULT_BENCHMARK.scenario.is_default())
        # a non-default scenario is labelled as scenario and does not alter the parsed instance
        sc = solve(inst, time_limit=60, max_iterations=50, scenario=Scenario(capacity_multiplier=1.5))
        self.assertEqual(sc.mode, "scenario")
        self.assertEqual(sc.capacity, int(inst.capacity * 1.5))
        self.assertEqual(inst.capacity, 90)

    def test_scenarios(self):
        inst = parse_vrp_text(random_instance_text(60, 100, seed=13))
        lb = -(-inst.total_demand // inst.capacity)
        r = solve(inst, time_limit=2, scenario=Scenario(max_vehicles=lb - 1))
        self.assertEqual(r.status, "no_feasible_solution")
        self.assertIn(NO_SOLUTION_MSG, r.message)
        r = solve(inst, time_limit=3, scenario=Scenario(max_vehicles=lb + 1))
        if r.feasible:
            self.assertLessEqual(r.vehicles, lb + 1)
        else:
            self.assertIn(NO_SOLUTION_MSG, r.message)
        r = solve(inst, time_limit=2, scenario=Scenario(max_route_length=1500))
        if r.feasible:
            self.assertTrue(all(d["distance"] <= 1500 for d in r.route_details))
        r = solve(inst, time_limit=2, scenario=Scenario(fixed_cost_per_vehicle=1000, cost_per_distance=2))
        self.assertTrue(r.feasible)
        self.assertAlmostEqual(r.total_cost, 2 * r.total_distance + 1000 * r.vehicles)
        r = solve(inst, time_limit=2, scenario=Scenario(demand_change_pct=10))
        self.assertTrue(r.feasible)
        self.assertGreater(r.total_demand, inst.total_demand)


if __name__ == "__main__":
    unittest.main()
