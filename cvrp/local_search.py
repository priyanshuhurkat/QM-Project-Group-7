"""Granular local search for the CVRP.

Neighbourhoods (all restricted to pairs (u, v) with v among the K nearest
neighbours of u, evaluated in O(1) with cached route loads / prefix loads):

* or-opt: move a segment of 1-3 consecutive customers starting at u next to v
  (before or after v, in either orientation) - k = 1 is the classic relocate;
  works inside a route and between routes;
* swap: exchange u with v (or with v's predecessor / successor) between routes;
* 2-opt inside a route (two variants that create edge (u, v));
* 2-opt* between routes (three tail-exchange variants that create edge (u, v)).

First-improvement strategy; the search stops when no move improves.  Capacity
is checked for every inter-route move.  Optional scenario features: a per-route
"bonus" when a move empties a route (fixed vehicle cost / fleet-limit penalty)
and a maximum route length (checked on the candidate routes before commit).

Pairs are skipped when neither route has changed since u was last examined
(timestamp technique), so a local search after a small perturbation only
re-examines the affected part of the solution.
"""
from __future__ import annotations

import time
from typing import Iterable, List, Optional

_perf = time.perf_counter
_EPS = -1e-9


class State:
    """Routes plus cached per-customer route/position and per-route load, prefix load and distance."""

    __slots__ = ("routes", "rid", "pos", "load", "cum", "dist", "D", "dem")

    def __init__(self, routes: Iterable[List[int]], n_nodes: int, D, dem):
        self.D = D
        self.dem = dem
        self.routes = [list(r) for r in routes if r]
        self.rid = [-1] * n_nodes
        self.pos = [-1] * n_nodes
        k = len(self.routes)
        self.load = [0] * k
        self.cum = [None] * k
        self.dist = [0] * k
        for r in range(k):
            self.update(r)

    def update(self, r: int) -> None:
        R = self.routes[r]
        D = self.D
        dem = self.dem
        rid = self.rid
        pos = self.pos
        cum = []
        s = 0
        d = 0
        prev = 0
        i = 0
        for c in R:
            rid[c] = r
            pos[c] = i
            i += 1
            s += dem[c]
            cum.append(s)
            d += D[prev][c]
            prev = c
        self.load[r] = s
        self.cum[r] = cum
        self.dist[r] = d + D[prev][0]

    def add_route(self, lst: List[int]) -> int:
        for r, R in enumerate(self.routes):
            if not R:
                self.routes[r] = lst
                self.update(r)
                return r
        self.routes.append(lst)
        self.load.append(0)
        self.cum.append(None)
        self.dist.append(0)
        r = len(self.routes) - 1
        self.update(r)
        return r

    def n_routes(self) -> int:
        return sum(1 for R in self.routes if R)

    def total_distance(self) -> int:
        return sum(self.dist)

    def compact(self) -> List[List[int]]:
        return [R[:] for R in self.routes if R]


def _route_len(lst, D) -> int:
    d = 0
    prev = 0
    for c in lst:
        d += D[prev][c]
        prev = c
    return d + D[prev][0]


class LocalSearch:
    def __init__(self, D, dem, Q: int, neighbors, lam: float = 0.0, max_len: Optional[float] = None,
                 max_vehicles: Optional[int] = None, penalty: float = 0.0):
        self.D = D
        self.dem = dem
        self.Q = Q
        self.neigh = neighbors
        self.lam = lam
        self.max_len = max_len
        self.max_vehicles = max_vehicles
        self.penalty = penalty
        n = len(D)
        self.customers = list(range(1, n))
        self.tested = [0] * n
        self.st: Optional[State] = None
        self.mod: List[int] = []
        self.counter = 0
        self.nroutes = 0

    # ------------------------------------------------------------------
    def _bonus(self) -> float:
        b = self.lam
        if self.max_vehicles is not None and self.nroutes > self.max_vehicles:
            b += self.penalty
        return b

    def _commit(self, changes) -> bool:
        if self.max_len is not None:
            lim = self.max_len + 1e-9
            for _, lst in changes:
                if _route_len(lst, self.D) > lim:
                    return False
        st = self.st
        self.counter += 1
        c = self.counter
        mod = self.mod
        for r, lst in changes:
            was = bool(st.routes[r])
            st.routes[r] = lst
            st.update(r)
            mod[r] = c
            if was and not lst:
                self.nroutes -= 1
        return True

    def _apply_oropt(self, ru, pu, k, rv, v, after, rev) -> bool:
        routes = self.st.routes
        Ru = routes[ru]
        seg = Ru[pu:pu + k]
        if rev:
            seg.reverse()
        newu = Ru[:pu] + Ru[pu + k:]
        if ru == rv:
            idx = newu.index(v) + (1 if after else 0)
            newu[idx:idx] = seg
            return self._commit(((ru, newu),))
        Rv = routes[rv]
        idx = self.st.pos[v] + (1 if after else 0)
        newv = Rv[:idx] + seg + Rv[idx:]
        return self._commit(((ru, newu), (rv, newv)))

    # ------------------------------------------------------------------
    def run(self, st: State, deadline: float, touched: Optional[Iterable[int]] = None, rng=None) -> bool:
        """Run local search in place on ``st``. Returns False if stopped by the deadline."""
        self.st = st
        nr = len(st.routes)
        if touched is None:
            self.mod = [1] * nr
        else:
            self.mod = [0] * nr
            for r in touched:
                self.mod[r] = 1
        self.counter = 1
        tested = self.tested
        for c in self.customers:
            tested[c] = 0
        self.nroutes = st.n_routes()
        rid = st.rid
        mod = self.mod
        improve = self._improve
        perf = _perf
        # Pass 1 examines customers of the touched routes (all routes for a full search);
        # each later pass examines customers of routes modified during the previous pass.
        if touched is None:
            order = self.customers[:]
        else:
            order = [c for r in sorted(set(touched)) for c in st.routes[r]]
        while order:
            if rng is not None:
                rng.shuffle(order)
            pass_start = self.counter
            for u in order:
                if perf() > deadline:
                    return False
                if rid[u] < 0:
                    continue
                while True:
                    last = tested[u]
                    tested[u] = self.counter
                    if not improve(u, last):
                        break
            if self.counter == pass_start:
                break
            order = [c for r, R in enumerate(st.routes) if mod[r] > pass_start for c in R]
        return True

    # ------------------------------------------------------------------
    def _improve(self, u: int, last: int) -> bool:
        st = self.st
        D = self.D
        dem = self.dem
        Q = self.Q
        routes = st.routes
        rid = st.rid
        pos = st.pos
        load = st.load
        cum = st.cum
        mod = self.mod
        commit = self._commit

        ru = rid[u]
        mod_ru = mod[ru]
        neigh_u = self.neigh[u]
        if mod_ru <= last:                       # cheap exit: nothing around u changed
            for v in neigh_u:
                rv = rid[v]
                if rv >= 0 and mod[rv] > last:
                    break
            else:
                return False
        Ru = routes[ru]
        nu = len(Ru)
        pu = pos[u]
        cu = cum[ru]
        up = Ru[pu - 1] if pu > 0 else 0
        ux = Ru[pu + 1] if pu + 1 < nu else 0
        Du = D[u]
        Dup = D[up]
        d_up_u = Dup[u]
        d_u_ux = Du[ux]
        load_ru = load[ru]
        dem_u = dem[u]
        pre_u = cu[pu - 1] if pu > 0 else 0
        cu_pu = cu[pu]
        bonus = self._bonus()

        segs = []
        for k in (1, 2, 3):
            e = pu + k - 1
            if e >= nu:
                break
            se = Ru[e]
            b = Ru[e + 1] if e + 1 < nu else 0
            segs.append((k, e, se, b, cu[e] - pre_u, d_up_u + D[se][b] - Dup[b]))

        for v in neigh_u:
            rv = rid[v]
            if rv < 0 or (mod_ru <= last and mod[rv] <= last):
                continue
            Rv = routes[rv]
            nv = len(Rv)
            pv = pos[v]
            vp = Rv[pv - 1] if pv > 0 else 0
            vy = Rv[pv + 1] if pv + 1 < nv else 0
            Dv = D[v]
            Dvp = D[vp]
            duv = Du[v]
            same = rv == ru
            load_rv = load[rv]

            # ---- or-opt / relocate ------------------------------------
            for (k, e, se, b, sl, rem) in segs:
                if same:
                    if pu <= pv <= e:
                        break
                    gain = rem
                else:
                    if load_rv + sl > Q:
                        break
                    gain = rem + bonus if k == nu else rem
                Dse = D[se]
                if not (same and v == up):           # insert between v and vy
                    dq = Dv[vy]
                    c = duv + Dse[vy] - dq
                    rev = False
                    if k > 1:
                        c2 = Dv[se] + Du[vy] - dq
                        if c2 < c:
                            c = c2
                            rev = True
                    if c - gain < _EPS and self._apply_oropt(ru, pu, k, rv, v, True, rev):
                        return True
                if not (same and v == b):            # insert between vp and v
                    dp = Dvp[v]
                    c = Dvp[u] + Dse[v] - dp
                    rev = False
                    if k > 1:
                        c2 = Dvp[se] + duv - dp
                        if c2 < c:
                            c = c2
                            rev = True
                    if c - gain < _EPS and self._apply_oropt(ru, pu, k, rv, v, False, rev):
                        return True

            if same:
                # ---- 2-opt (intra-route) ------------------------------
                delta = duv + D[ux][vy] - d_u_ux - Dv[vy]
                if delta < _EPS:
                    a, z = (pu, pv) if pu < pv else (pv, pu)
                    new = Ru[:a + 1] + Ru[a + 1:z + 1][::-1] + Ru[z + 1:]
                    if commit(((ru, new),)):
                        return True
                delta = duv + Dup[vp] - d_up_u - Dvp[v]
                if delta < _EPS:
                    a, z = (pu, pv) if pu < pv else (pv, pu)
                    new = Ru[:a] + Ru[a:z][::-1] + Ru[z:]
                    if commit(((ru, new),)):
                        return True
                continue

            # ---- swap (inter-route): u with v, v's successor or predecessor
            for w, pw in ((v, pv), (vy, pv + 1), (vp, pv - 1)):
                if w == 0:
                    continue
                dw = dem[w]
                if load_ru - dem_u + dw > Q or load_rv - dw + dem_u > Q:
                    continue
                wp = Rv[pw - 1] if pw > 0 else 0
                wn = Rv[pw + 1] if pw + 1 < nv else 0
                Dw = D[w]
                delta = (Dup[w] + Dw[ux] - d_up_u - d_u_ux
                         + D[wp][u] + Du[wn] - D[wp][w] - Dw[wn])
                if delta < _EPS:
                    nu_list = Ru[:]
                    nu_list[pu] = w
                    nv_list = Rv[:]
                    nv_list[pw] = u
                    if commit(((ru, nu_list), (rv, nv_list))):
                        return True

            # ---- 2-opt* (inter-route) ---------------------------------
            cv = cum[rv]
            cv_pv = cv[pv]
            pre_v = cv[pv - 1] if pv > 0 else 0
            # (a) edges (u,v),(ux,vy): r1 = Ru[..u] + rev(Rv[..v]), r2 = rev(Ru[ux..]) + Rv[vy..]
            if cu_pu + cv_pv <= Q and load_ru - cu_pu + load_rv - cv_pv <= Q:
                delta = duv + D[ux][vy] - d_u_ux - Dv[vy]
                if pu == nu - 1 and pv == nv - 1:
                    delta -= bonus
                if delta < _EPS:
                    r1 = Ru[:pu + 1] + Rv[:pv + 1][::-1]
                    r2 = Ru[pu + 1:][::-1] + Rv[pv + 1:]
                    if commit(((ru, r1), (rv, r2))):
                        return True
            # (b) edges (u,v),(vp,ux): r1 = Ru[..u] + Rv[v..], r2 = Rv[..vp] + Ru[ux..]
            if cu_pu + load_rv - pre_v <= Q and pre_v + load_ru - cu_pu <= Q:
                delta = duv + Dvp[ux] - d_u_ux - Dvp[v]
                if pv == 0 and pu == nu - 1:
                    delta -= bonus
                if delta < _EPS:
                    r1 = Ru[:pu + 1] + Rv[pv:]
                    r2 = Rv[:pv] + Ru[pu + 1:]
                    if commit(((ru, r1), (rv, r2))):
                        return True
            # (c) edges (u,v),(up,vp): r1 = Ru[..up] + rev(Rv[..vp]), r2 = rev(Ru[u..]) + Rv[v..]
            if pre_u + pre_v <= Q and load_ru - pre_u + load_rv - pre_v <= Q:
                delta = duv + Dup[vp] - d_up_u - Dvp[v]
                if pu == 0 and pv == 0:
                    delta -= bonus
                if delta < _EPS:
                    r1 = Ru[:pu] + Rv[:pv][::-1]
                    r2 = Ru[pu:][::-1] + Rv[pv:]
                    if commit(((ru, r1), (rv, r2))):
                        return True
        return False
