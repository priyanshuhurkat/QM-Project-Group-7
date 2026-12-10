"""High-level solver API and command-line entry point.

Library use::

    from cvrp import parse_vrp
    from cvrp.solve import solve
    inst = parse_vrp("Instance_1.vrp")
    res = solve(inst)                    # DEFAULT_BENCHMARK: 30 s, seed 42, no scenario
    print(res.total_distance, res.validation["feasible"])

Command line::

    .venv\\Scripts\\python.exe -m cvrp.solve Instance_1.vrp --time 30 --seed 42 --json results/Instance_1.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .distance import distance_matrix
from .parser import Instance, VRPFormatError, parse_vrp
from .search import optimize
from .validate import validate_solution

NO_SOLUTION_MSG = "No feasible solution found within the limit — not a proof of infeasibility."


@dataclass(frozen=True)
class Scenario:
    """Optional operating conditions. All defaults = benchmark (no change)."""
    capacity_multiplier: float = 1.0
    demand_change_pct: float = 0.0
    max_vehicles: Optional[int] = None
    max_route_length: Optional[float] = None
    fixed_cost_per_vehicle: float = 0.0
    cost_per_distance: float = 1.0

    def is_default(self) -> bool:
        return self == Scenario()

    def check(self) -> None:
        if not self.capacity_multiplier > 0:
            raise ValueError("capacity_multiplier must be > 0")
        if not self.demand_change_pct > -100:
            raise ValueError("demand_change_pct must be > -100")
        if self.max_vehicles is not None and self.max_vehicles < 1:
            raise ValueError("max_vehicles must be >= 1")
        if self.max_route_length is not None and not self.max_route_length > 0:
            raise ValueError("max_route_length must be > 0")
        if self.fixed_cost_per_vehicle < 0:
            raise ValueError("fixed_cost_per_vehicle must be >= 0")
        if not self.cost_per_distance > 0:
            raise ValueError("cost_per_distance must be > 0")


@dataclass(frozen=True)
class BenchmarkConfig:
    time_limit: float = 30.0
    seed: int = 42
    capacity: str = "original (from the input file)"
    fleet: str = "unrestricted number of homogeneous vehicles"
    distance: str = "EUC_2D integer edges floor(sqrt(dx^2+dy^2)+0.5), summed incl. both depot legs"
    objective: str = "minimise total distance"
    extra_constraints: str = "none"
    scenario: Scenario = Scenario()


DEFAULT_BENCHMARK = BenchmarkConfig()


@dataclass
class SolveResult:
    instance_name: str
    mode: str
    status: str                      # feasible | no_feasible_solution | invalid_output
    message: str
    n_customers: int
    capacity: int
    total_demand: int
    lower_bound_vehicles: int
    depot_id: int
    routes: List[List[int]]          # original node IDs, [depot, ..., depot]
    route_details: List[Dict]
    total_distance: Optional[int]
    vehicles: int
    total_cost: Optional[float]
    elapsed: float
    time_to_best: Optional[float]
    iterations: int
    time_limit: float
    seed: int
    scenario: Dict
    constructions: Dict
    trace: List
    validation: Dict
    search_settings: Dict = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        return self.status == "feasible"

    def to_dict(self) -> Dict:
        return dataclasses.asdict(self)


def apply_scenario(instance: Instance, scenario: Scenario) -> Instance:
    """Return the instance with scenario capacity/demand changes applied (benchmark data untouched)."""
    if scenario.capacity_multiplier == 1.0 and scenario.demand_change_pct == 0.0:
        return instance
    cap = max(1, int(math.floor(instance.capacity * scenario.capacity_multiplier + 1e-9)))
    f = 1.0 + scenario.demand_change_pct / 100.0
    dem = tuple(0 if i == 0 else int(math.floor(d * f + 0.5)) for i, d in enumerate(instance.demands))
    return instance.with_changes(capacity=cap, demands=dem)


def _mode(scenario_active: bool, time_limit: float, seed: int) -> str:
    if scenario_active:
        return "scenario"
    if time_limit == DEFAULT_BENCHMARK.time_limit and seed == DEFAULT_BENCHMARK.seed:
        return "benchmark"
    return "base model (non-default time/seed)"


def solve(instance: Instance, time_limit: float = DEFAULT_BENCHMARK.time_limit,
          seed: int = DEFAULT_BENCHMARK.seed, scenario: Optional[Scenario] = None,
          progress_callback: Optional[Callable[[Dict], None]] = None,
          max_iterations: Optional[int] = None) -> SolveResult:
    """Solve a parsed instance. With ``scenario=None`` (or default Scenario) this is the benchmark path."""
    scenario = scenario or Scenario()
    scenario.check()
    active = not scenario.is_default()

    t0 = time.perf_counter()                       # timer starts BEFORE any optimisation preprocessing
    inst = apply_scenario(instance, scenario) if active else instance
    Q = inst.capacity
    dem = list(inst.demands)
    lam = scenario.fixed_cost_per_vehicle / scenario.cost_per_distance
    maxv = scenario.max_vehicles
    maxlen = scenario.max_route_length
    lb = int(math.ceil(inst.total_demand / Q)) if Q > 0 else 0

    reason = None
    over = [inst.node_ids[i] for i in range(1, len(dem)) if dem[i] > Q]
    if over:
        reason = f"customer demand exceeds the scenario capacity {Q} for node(s) {over[:10]}"
    elif maxv is not None and maxv < lb:
        reason = f"maximum vehicles {maxv} is below the capacity lower bound {lb}"

    D_np = distance_matrix(inst.coords)
    D = D_np.tolist()
    if reason is None and maxlen is not None:
        far = [inst.node_ids[i] for i in range(1, len(D)) if 2 * D[0][i] > maxlen]
        if far:
            reason = f"depot round trip exceeds the maximum route length for node(s) {far[:10]}"

    out: Dict = {"best_routes": None, "best_distance": None, "time_best": None, "iterations": 0,
                 "trace": [], "constructions": {}, "settings": {}}
    if reason is None:
        out = optimize(D_np, D, list(inst.coords), dem, Q, t0, time_limit, seed,
                       lam=lam, max_vehicles=maxv, max_len=maxlen,
                       progress=progress_callback, max_iterations=max_iterations)
    elapsed = time.perf_counter() - t0             # optimisation time; validation below is excluded

    depot = inst.depot_id
    ids = inst.node_ids
    routes_ids: List[List[int]] = []
    if out["best_routes"] is not None:
        routes_ids = [[depot] + [ids[c] for c in r] + [depot] for r in out["best_routes"]]

    if out["best_routes"] is None:
        report = None
        status = "no_feasible_solution"
        msg = NO_SOLUTION_MSG + (f" ({reason})" if reason else "")
    else:
        report = validate_solution(inst, routes_ids, out["best_distance"],
                                   max_vehicles=maxv, max_route_length=maxlen)
        if report.feasible:
            status, msg = "feasible", "Feasible solution (independently validated)."
        else:
            status, msg = "invalid_output", "Solver output FAILED independent validation: " + "; ".join(report.errors[:5])

    details = []
    if report is not None:
        for k, (r, d, l) in enumerate(zip(routes_ids, report.route_distances, report.route_loads), 1):
            details.append({"vehicle": k, "sequence": r, "customers": len(r) - 2, "distance": d,
                            "load": l, "capacity": Q, "utilization": l / Q})

    dist = report.total_distance if report is not None else None
    cost = None
    if dist is not None:
        cost = scenario.cost_per_distance * dist + scenario.fixed_cost_per_vehicle * len(routes_ids)

    return SolveResult(
        instance_name=inst.name,
        mode=_mode(active, time_limit, seed),
        status=status,
        message=msg,
        n_customers=inst.n_customers,
        capacity=Q,
        total_demand=inst.total_demand,
        lower_bound_vehicles=lb,
        depot_id=depot,
        routes=routes_ids,
        route_details=details,
        total_distance=dist,
        vehicles=len(routes_ids),
        total_cost=cost,
        elapsed=elapsed,
        time_to_best=out["time_best"],
        iterations=out["iterations"],
        time_limit=time_limit,
        seed=seed,
        scenario=dataclasses.asdict(scenario),
        constructions=out["constructions"],
        trace=out["trace"],
        validation=report.to_dict() if report is not None else {"feasible": False, "errors": [msg]},
        search_settings=out.get("settings", {}),
    )


def solve_file(path, **kwargs) -> SolveResult:
    return solve(parse_vrp(Path(path)), **kwargs)


# ----------------------------------------------------------------------
def _print_result(res: SolveResult, show_routes: bool = True) -> None:
    p = print
    p(f"Instance        : {res.instance_name}  ({res.n_customers} customers, capacity {res.capacity}, depot {res.depot_id})")
    p(f"Mode            : {res.mode}  (time limit {res.time_limit:g} s, seed {res.seed})")
    if res.mode == "scenario":
        p(f"Scenario        : {res.scenario}")
    p(f"Status          : {res.status.upper()} - {res.message}")
    p(f"Validator       : {'PASS' if res.validation.get('feasible') else 'FAIL'}"
      + ("" if res.validation.get("feasible") else f"  {res.validation.get('errors', [])[:5]}"))
    if res.total_distance is not None:
        p(f"Total distance  : {res.total_distance}")
        if res.mode == "scenario" and res.total_cost is not None:
            p(f"Total cost      : {res.total_cost:.2f}")
    p(f"Vehicles        : {res.vehicles}  (LB = ceil(total demand {res.total_demand} / capacity {res.capacity}) = {res.lower_bound_vehicles})")
    c = res.constructions
    if c:
        p("Constructions   : " + ", ".join(f"{k}={v['distance']} ({v['vehicles']} veh)" for k, v in c.items()))
    tb = "n/a" if res.time_to_best is None else f"{res.time_to_best:.2f} s"
    p(f"Elapsed (opt.)  : {res.elapsed:.2f} s   best found at: {tb}   iterations: {res.iterations}")
    if show_routes:
        for d in res.route_details:
            seq = " ".join(str(x) for x in d["sequence"])
            p(f"  Vehicle {d['vehicle']:>3}: load {d['load']}/{d['capacity']} ({100 * d['utilization']:.1f}%), "
              f"distance {d['distance']}: {seq}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cvrp.solve", description="Solve a CVRP .vrp file (own heuristics).")
    ap.add_argument("file", help="path to a TSPLIB-style CVRP .vrp file (any filename)")
    ap.add_argument("--time", type=float, default=DEFAULT_BENCHMARK.time_limit, help="time limit in seconds (default 30)")
    ap.add_argument("--seed", type=int, default=DEFAULT_BENCHMARK.seed, help="random seed (default 42)")
    ap.add_argument("--json", help="write the full result as JSON to this path")
    ap.add_argument("--no-routes", action="store_true", help="do not print the route list")
    g = ap.add_argument_group("optional scenario settings (off by default; never used in benchmark mode)")
    g.add_argument("--capacity-mult", type=float, default=1.0)
    g.add_argument("--demand-change", type=float, default=0.0, help="percent change of every customer demand")
    g.add_argument("--max-vehicles", type=int, default=None)
    g.add_argument("--max-route-length", type=float, default=None)
    g.add_argument("--fixed-cost", type=float, default=0.0, help="fixed cost per vehicle used")
    g.add_argument("--cost-per-distance", type=float, default=1.0)
    a = ap.parse_args(argv)

    try:
        inst = parse_vrp(Path(a.file))
    except (VRPFormatError, OSError) as e:
        print(f"Input error: {e}", file=sys.stderr)
        return 2
    sc = Scenario(a.capacity_mult, a.demand_change, a.max_vehicles, a.max_route_length,
                  a.fixed_cost, a.cost_per_distance)
    res = solve(inst, time_limit=a.time, seed=a.seed, scenario=sc)
    _print_result(res, not a.no_routes)
    if a.json:
        p = Path(a.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res.to_dict(), indent=1), encoding="utf-8")
        print(f"JSON written to {p}")
    return 0 if res.feasible else 1


if __name__ == "__main__":
    sys.exit(main())
