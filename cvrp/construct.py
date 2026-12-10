"""Construction heuristics: parallel Clarke-Wright savings, sweep, nearest neighbour.

All functions work on internal indices (depot = 0) and return a list of routes,
each route a list of customer indices without the depot.
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np


def clarke_wright(D_np: np.ndarray, dem, Q: int, max_len: Optional[float] = None,
                  include_nonpositive: bool = False) -> List[List[int]]:
    """Parallel savings algorithm. Savings are computed vectorised and sorted once."""
    n = D_np.shape[0]
    m = n - 1
    if m <= 0:
        return []
    d0 = D_np[0, 1:].astype(np.int64)
    S = d0[:, None] + d0[None, :] - D_np[1:, 1:]
    iu, ju = np.triu_indices(m, 1)
    s = S[iu, ju]
    if not include_nonpositive:
        mask = s > 0
        iu, ju, s = iu[mask], ju[mask], s[mask]
    order = np.argsort(-s, kind="stable")
    I = (iu[order] + 1).tolist()
    J = (ju[order] + 1).tolist()
    SV = s[order].tolist()

    D0 = D_np[0].tolist()
    route_of = list(range(n))
    routes = {c: [c] for c in range(1, n)}
    load = {c: dem[c] for c in range(1, n)}
    length = {c: 2 * D0[c] for c in range(1, n)}
    for i, j, sv in zip(I, J, SV):
        ri = route_of[i]
        rj = route_of[j]
        if ri == rj or load[ri] + load[rj] > Q:
            continue
        if max_len is not None and length[ri] + length[rj] - sv > max_len:
            continue
        Ri = routes[ri]
        Rj = routes[rj]
        if Ri[-1] == i:
            a = Ri
        elif Ri[0] == i:
            a = Ri[::-1]
        else:
            continue
        if Rj[0] == j:
            b = Rj
        elif Rj[-1] == j:
            b = Rj[::-1]
        else:
            continue
        routes[ri] = a + b
        for c in Rj:
            route_of[c] = ri
        del routes[rj]
        load[ri] += load.pop(rj)
        length[ri] = length[ri] + length.pop(rj) - sv
    return list(routes.values())


def sweep(coords, dem, Q: int, D, max_len: Optional[float] = None) -> List[List[int]]:
    """Polar-angle sweep around the depot; a route is closed when capacity (or length) would be exceeded."""
    n = len(coords)
    x0, y0 = coords[0]
    order = sorted(range(1, n), key=lambda c: (math.atan2(coords[c][1] - y0, coords[c][0] - x0), D[0][c], c))
    routes: List[List[int]] = []
    cur: List[int] = []
    load = 0
    length = 0
    for c in order:
        if cur:
            new_len = length - D[cur[-1]][0] + D[cur[-1]][c] + D[c][0]
            if load + dem[c] > Q or (max_len is not None and new_len > max_len):
                routes.append(cur)
                cur, load, length = [c], dem[c], 2 * D[0][c]
            else:
                cur.append(c)
                load += dem[c]
                length = new_len
        else:
            cur, load, length = [c], dem[c], 2 * D[0][c]
    if cur:
        routes.append(cur)
    return routes


def nearest_neighbour(D, dem, Q: int, max_len: Optional[float] = None) -> List[List[int]]:
    """Repeatedly go to the nearest unvisited customer that still fits; return to depot when none fits."""
    n = len(D)
    unvisited = set(range(1, n))
    routes: List[List[int]] = []
    while unvisited:
        route: List[int] = []
        load = 0
        length = 0
        last = 0
        while True:
            best = -1
            bd = None
            Dl = D[last]
            for c in unvisited:
                if load + dem[c] > Q:
                    continue
                if max_len is not None and length + Dl[c] + D[c][0] > max_len:
                    continue
                key = (Dl[c], c)
                if bd is None or key < bd:
                    bd = key
                    best = c
            if best < 0:
                break
            route.append(best)
            unvisited.discard(best)
            load += dem[best]
            length += Dl[best]
            last = best
        if not route:
            break  # remaining customers cannot be served under the limits
        routes.append(route)
    return routes
