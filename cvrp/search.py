"""Iterated ruin-and-recreate with simulated-annealing acceptance.

Start: parallel Clarke-Wright savings + granular local search.
Each iteration (on a copy of the current solution):
  * ruin   - remove ~10-40 customers: strings of consecutive customers taken
             from geographically nearby routes (SISR-style), or dissolve a
             small route; occasionally try to empty the smallest route
             (reinsertion without opening new routes);
  * recreate - reinsert the removed customers in random order by cheapest
             feasible insertion (granular positions first, full scan fallback,
             new route if allowed and cheaper / necessary);
  * local search on the touched routes;
  * accept by simulated annealing (temperature decays geometrically to near
    zero at the deadline); the global best feasible solution is always kept.

All randomness comes from one ``random.Random(seed)``.  The deadline is checked
inside the main loop and inside the local search.
"""
from __future__ import annotations

import math
import random
import time
from typing import Callable, Dict, List, Optional

import numpy as np

from .construct import clarke_wright, nearest_neighbour, sweep
from .distance import routes_distance
from .local_search import LocalSearch, State

_perf = time.perf_counter
INF = float("inf")

# Default algorithm settings (identical for every instance).
GRANULAR_K = 30            # nearest neighbours used by local search / insertion
ADJ_SIZE = 100             # neighbour list length used to pick nearby routes in the ruin step
RUIN_MIN, RUIN_MAX = 10, 40
MAX_STRING = 12            # max length of one removed string
P_DISSOLVE = 0.10          # probability of "dissolve a small route" ruin
P_EMPTY = 0.05             # probability of "try to empty the smallest route"
P_EMPTY_OVER_LIMIT = 0.30  # same, while the fleet limit (scenario) is violated
T0_FACTOR = 0.3            # start temperature = T0_FACTOR * average edge length of the start solution
TF_RATIO = 1e-3            # final temperature = TF_RATIO * start temperature
SAFETY_MARGIN = 0.25       # seconds reserved before the hard limit (bookkeeping + OS scheduling jitter)


def build_neighbors(D_np: np.ndarray, K: int, adj_size: int = ADJ_SIZE):
    n = D_np.shape[0]
    order = np.argsort(D_np, axis=1, kind="stable")
    neigh: List[List[int]] = [[] for _ in range(n)]
    adj: List[List[int]] = [[] for _ in range(n)]
    L = max(K, adj_size)
    for c in range(1, n):
        row = order[c].tolist()
        lst = []
        for j in row:
            if j != 0 and j != c:
                lst.append(j)
                if len(lst) >= L:
                    break
        neigh[c] = lst[:K]
        adj[c] = lst
    return neigh, adj


def _remove_string_near(st: State, rng, adj, seed_c: int, n_remove: int, removed: List[int], touched: set) -> None:
    routes, rid, pos = st.routes, st.rid, st.pos
    for c in [seed_c] + adj[seed_c]:
        if len(removed) >= n_remove:
            break
        r = rid[c]
        if r < 0 or r in touched:
            continue
        R = routes[r]
        lmax = min(len(R), MAX_STRING)
        l = rng.randint(1, lmax)
        p = pos[c]
        start = rng.randint(max(0, p - l + 1), min(p, len(R) - l))
        seg = R[start:start + l]
        routes[r] = R[:start] + R[start + l:]
        st.update(r)
        for x in seg:
            rid[x] = -1
        removed.extend(seg)
        touched.add(r)


def _remove_route(st: State, r: int, removed: List[int], touched: set) -> None:
    R = st.routes[r]
    removed.extend(R)
    for x in R:
        st.rid[x] = -1
    st.routes[r] = []
    st.update(r)
    touched.add(r)


def _recreate(st: State, removed: List[int], rng, D, dem, Q, neigh, lam, max_vehicles, penalty,
              max_len, allow_new: bool, touched: set) -> bool:
    rng.shuffle(removed)
    routes, rid, pos, load, dist = st.routes, st.rid, st.pos, st.load, st.dist
    nr = st.n_routes()
    for c in removed:
        Dc = D[c]
        dc = dem[c]
        best_cost = INF
        best_r = -1
        best_i = -1
        for v in neigh[c]:
            r = rid[v]
            if r < 0 or load[r] + dc > Q:
                continue
            R = routes[r]
            p = pos[v]
            q = R[p + 1] if p + 1 < len(R) else 0
            cost = Dc[v] + Dc[q] - D[v][q]
            if cost < best_cost and (max_len is None or dist[r] + cost <= max_len):
                best_cost, best_r, best_i = cost, r, p + 1
            q = R[p - 1] if p > 0 else 0
            cost = Dc[q] + Dc[v] - D[q][v]
            if cost < best_cost and (max_len is None or dist[r] + cost <= max_len):
                best_cost, best_r, best_i = cost, r, p
        if best_r < 0:                      # fallback: every position of every route
            for r, R in enumerate(routes):
                if not R or load[r] + dc > Q:
                    continue
                prev = 0
                Dprev = D[0]
                for i in range(len(R) + 1):
                    nxt = R[i] if i < len(R) else 0
                    cost = Dc[prev] + Dc[nxt] - Dprev[nxt]
                    if cost < best_cost and (max_len is None or dist[r] + cost <= max_len):
                        best_cost, best_r, best_i = cost, r, i
                    prev = nxt
                    Dprev = D[nxt]
        if allow_new and (max_len is None or 2 * Dc[0] <= max_len):
            new_cost = 2 * Dc[0] + lam
            if max_vehicles is not None and nr >= max_vehicles:
                new_cost += penalty
            if best_r < 0 or new_cost < best_cost:
                touched.add(st.add_route([c]))
                nr += 1
                continue
        if best_r < 0:
            return False
        routes[best_r].insert(best_i, c)
        st.update(best_r)
        touched.add(best_r)
    return True


def optimize(D_np: np.ndarray, D, coords, dem, Q: int, t0: float, time_limit: float, seed: int = 42, *,
             lam: float = 0.0, max_vehicles: Optional[int] = None, max_len: Optional[float] = None,
             progress: Optional[Callable[[Dict], None]] = None, progress_interval: float = 0.5,
             max_iterations: Optional[int] = None, K: int = GRANULAR_K) -> Dict:
    """Run the full heuristic. ``t0`` is the perf_counter value at which the run started
    (before distance-matrix construction); the search stops at ``t0 + time_limit``."""
    deadline = t0 + max(0.0, time_limit - SAFETY_MARGIN)
    rng = random.Random(seed)
    n = len(D)
    ncust = n - 1

    def elapsed() -> float:
        return _perf() - t0

    neigh, adj = build_neighbors(D_np, K)

    # ---- constructions ---------------------------------------------------
    need_all_savings = lam > 0 or max_vehicles is not None
    constructions: Dict[str, Dict] = {}
    cw = clarke_wright(D_np, dem, Q, max_len=max_len, include_nonpositive=need_all_savings)
    constructions["clarke_wright"] = {"distance": routes_distance(cw, D), "vehicles": len(cw),
                                      "elapsed": elapsed()}
    sw = sweep(coords, dem, Q, D, max_len)
    constructions["sweep"] = {"distance": routes_distance(sw, D), "vehicles": len(sw),
                              "complete": sum(len(r) for r in sw) == ncust}
    nn = nearest_neighbour(D, dem, Q, max_len)
    constructions["nearest_neighbour"] = {"distance": routes_distance(nn, D), "vehicles": len(nn),
                                          "complete": sum(len(r) for r in nn) == ncust}

    penalty = 0.0
    if max_vehicles is not None:
        penalty = 2.0 * max(1.0, constructions["clarke_wright"]["distance"] / max(1, len(cw)))

    def objective(dist: float, nr: int) -> float:
        o = dist + lam * nr
        if max_vehicles is not None and nr > max_vehicles:
            o += penalty * (nr - max_vehicles)
        return o

    def fleet_ok(nr: int) -> bool:
        return max_vehicles is None or nr <= max_vehicles

    ls = LocalSearch(D, dem, Q, neigh, lam=lam, max_len=max_len, max_vehicles=max_vehicles, penalty=penalty)

    st = State(cw, n, D, dem)
    ls.run(st, deadline, None, rng)
    cur = st.compact()
    cur_dist = st.total_distance()
    cur_obj = objective(cur_dist, len(cur))
    constructions["clarke_wright_local_search"] = {"distance": cur_dist, "vehicles": len(cur),
                                                   "elapsed": elapsed()}

    best: Optional[List[List[int]]] = None
    best_obj = INF
    best_dist = None
    time_best = None
    trace = []
    if fleet_ok(len(cur)):
        best, best_obj, best_dist, time_best = cur, cur_obj, cur_dist, elapsed()
        trace.append((round(time_best, 4), best_dist, best_obj))

    T0 = max(1e-6, T0_FACTOR * cur_dist / max(1, ncust + len(cur)))
    Tf = T0 * TF_RATIO
    hi = min(RUIN_MAX, max(1, ncust // 2))
    lo = min(RUIN_MIN, hi)

    it = 0
    accepted = 0
    last_cb = -INF
    while ncust > 0:
        now = _perf()
        if now >= deadline:
            break
        if max_iterations is not None and it >= max_iterations:
            break
        if max_iterations is not None:
            frac = it / max_iterations
        else:
            frac = min(1.0, (now - t0) / max(1e-9, deadline - t0))
        T = T0 * (Tf / T0) ** frac
        it += 1

        cand = State(cur, n, D, dem)
        removed: List[int] = []
        touched: set = set()
        n_remove = rng.randint(lo, hi)
        nr = len(cur)
        p_empty = P_EMPTY_OVER_LIMIT if not fleet_ok(nr) else P_EMPTY
        x = rng.random()
        allow_new = True
        if x < p_empty and nr > 1:
            r = min(range(len(cand.routes)), key=lambda q: (cand.load[q], len(cand.routes[q]), q))
            _remove_route(cand, r, removed, touched)
            allow_new = False
        elif x < p_empty + P_DISSOLVE and nr > 1:
            rs = sorted(range(len(cand.routes)), key=lambda q: (len(cand.routes[q]), q))
            r = rs[rng.randrange(max(1, len(rs) // 3))]
            _remove_route(cand, r, removed, touched)
            if len(removed) < n_remove:
                _remove_string_near(cand, rng, adj, removed[rng.randrange(len(removed))], n_remove, removed, touched)
        else:
            seed_c = rng.randrange(1, n)
            _remove_string_near(cand, rng, adj, seed_c, n_remove, removed, touched)

        ok = _recreate(cand, removed, rng, D, dem, Q, neigh, lam, max_vehicles, penalty, max_len,
                       allow_new, touched)
        if ok:
            ls.run(cand, deadline, sorted(touched), rng)
            c_dist = cand.total_distance()
            c_nr = cand.n_routes()
            c_obj = objective(c_dist, c_nr)
            if c_obj <= cur_obj or rng.random() < math.exp(-(c_obj - cur_obj) / T):
                cur = cand.compact()
                cur_obj = c_obj
                accepted += 1
                if fleet_ok(c_nr) and c_obj < best_obj - 1e-9:
                    best, best_obj, best_dist, time_best = cur, c_obj, c_dist, elapsed()
                    trace.append((round(time_best, 4), best_dist, best_obj))

        if progress is not None:
            t = elapsed()
            if t - last_cb >= progress_interval:
                last_cb = t
                progress({"elapsed": t, "time_limit": time_limit, "iterations": it,
                          "best_distance": best_dist, "best_objective": None if best is None else best_obj,
                          "best_vehicles": None if best is None else len(best)})

    return {
        "best_routes": best,
        "best_distance": best_dist,
        "best_objective": None if best is None else best_obj,
        "time_best": time_best,
        "iterations": it,
        "accepted": accepted,
        "trace": trace,
        "constructions": constructions,
        "settings": {"K": K, "ruin_min": lo, "ruin_max": hi, "max_string": MAX_STRING,
                     "p_dissolve": P_DISSOLVE, "p_empty": P_EMPTY, "T0": T0, "Tf": Tf,
                     "penalty": penalty, "seed": seed},
    }
