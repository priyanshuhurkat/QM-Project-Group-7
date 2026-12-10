"""Independent solution validator.

Works only from the parsed input (original node IDs, coordinates, demands,
capacity, depot) and the routes expressed in ORIGINAL node IDs, each route
written as [depot, c1, ..., ck, depot].  It recomputes every edge with its own
EUC_2D formula (no use of the solver's distance matrix) and never trusts
values reported by the solver.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Sequence

from .parser import Instance


def _edge(a, b) -> int:
    return int(math.floor(math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) + 0.5))


@dataclass
class ValidationReport:
    feasible: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    total_distance: Optional[int] = None
    reported_distance: Optional[int] = None
    vehicles: int = 0
    route_distances: List[int] = field(default_factory=list)
    route_loads: List[int] = field(default_factory=list)
    missing_customers: List[int] = field(default_factory=list)
    duplicate_customers: List[int] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def validate_solution(instance: Instance, routes: Sequence[Sequence[int]],
                      reported_distance: Optional[int] = None, *,
                      max_vehicles: Optional[int] = None,
                      max_route_length: Optional[float] = None,
                      max_errors: int = 50) -> ValidationReport:
    depot = instance.depot_id
    coord = dict(zip(instance.node_ids, instance.coords))
    demand = dict(zip(instance.node_ids, instance.demands))
    customers = set(instance.node_ids) - {depot}
    Q = instance.capacity

    errors: List[str] = []
    warnings: List[str] = []
    visits: Counter = Counter()
    route_d: List[int] = []
    route_l: List[int] = []
    total = 0
    vehicles = 0

    for k, route in enumerate(routes, 1):
        route = list(route)
        if len(route) < 2 or route[0] != depot or route[-1] != depot:
            errors.append(f"route {k} does not start and end at depot {depot}")
        inner = route[1:-1] if len(route) >= 2 else route
        if not inner:
            warnings.append(f"route {k} is empty (ignored, not counted as a vehicle)")
            route_d.append(0)
            route_l.append(0)
            continue
        vehicles += 1
        bad = False
        load = 0
        for c in inner:
            if c == depot:
                errors.append(f"route {k} visits the depot in the middle of the route")
                bad = True
            elif c not in customers:
                errors.append(f"route {k} contains unknown node ID {c!r}")
                bad = True
            else:
                visits[c] += 1
                load += demand[c]
        route_l.append(load)
        if load > Q:
            errors.append(f"route {k} load {load} exceeds capacity {Q}")
        if bad or route[0] not in coord or route[-1] not in coord:
            route_d.append(0)
            continue
        d = 0
        for a, b in zip(route[:-1], route[1:]):
            d += _edge(coord[a], coord[b])
        route_d.append(d)
        total += d
        if max_route_length is not None and d > max_route_length + 1e-9:
            errors.append(f"route {k} length {d} exceeds the maximum route length {max_route_length}")

    missing = sorted(customers - set(visits))
    dups = sorted(c for c, m in visits.items() if m > 1)
    if missing:
        errors.append(f"{len(missing)} customer(s) not visited: {missing[:20]}{' ...' if len(missing) > 20 else ''}")
    if dups:
        errors.append(f"{len(dups)} customer(s) visited more than once: {dups[:20]}{' ...' if len(dups) > 20 else ''}")
    if max_vehicles is not None and vehicles > max_vehicles:
        errors.append(f"{vehicles} vehicles used, more than the maximum {max_vehicles}")
    if reported_distance is not None and reported_distance != total:
        errors.append(f"reported total distance {reported_distance} differs from recomputed {total}")

    if len(errors) > max_errors:
        errors = errors[:max_errors] + [f"... {len(errors) - max_errors} more error(s)"]
    return ValidationReport(
        feasible=not errors,
        errors=errors,
        warnings=warnings,
        total_distance=total,
        reported_distance=reported_distance,
        vehicles=vehicles,
        route_distances=route_d,
        route_loads=route_l,
        missing_customers=missing,
        duplicate_customers=dups,
    )
