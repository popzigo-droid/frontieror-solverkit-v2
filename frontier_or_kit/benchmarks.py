"""Built-in NP-hard Operations Research benchmark suite (v2.0.0) with independent verifiers.

Includes four classical combinatorial optimization families upgraded with exact
incremental evaluation and literature-grade neighborhoods:
1. CVRPTW — Savelsbergh O(1) forward-time-slack metadata, 2-opt*, Or-opt,
            Regret-2/Regret-3 repair, and fleet-elimination ejection squeeze.
2. JSSP   — Disjunctive graph heads/tails (r_v, q_v), Nowicki-Smutnicki N5 &
            Zhang N7 critical-block neighborhoods, and fast TSAB Tabu Search.
3. MDBP   — Scarcity-weighted Panigrahy dot-product vector alignment, incremental
            loads, 1-0/1-1/2-1 moves, and weak-bin ejection chains.
4. QAP    — Exact O(n^2) Taillard incremental swap-delta matrix (both symmetric
            and general asymmetric instances) + Robust Tabu Search (RoTS).

Every family guarantees:
- Independent zero-tolerance constraint verification (no cache reuse inside verify())
- Deterministic instance generation & JSON round-trip serialization
- Edge-case safety for tiny instances
- Pure Python 3.10+ standard library (zero mandatory external dependencies)
"""

from __future__ import annotations

import math
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from frontier_or_kit.types import (
    DestroyOperator,
    FeasibilityResult,
    ProblemAdapter,
    RepairOperator,
)


# =============================================================================
# 1. CVRPTW — Capacitated Vehicle Routing Problem with Time Windows
# =============================================================================


class _CVRPTWRouteMeta:
    """Precomputed O(1) Savelsbergh forward/backward slack state for a feasible route."""

    __slots__ = ("load", "dist_sum", "prefix_load", "prefix_dep", "suffix_latest")

    def __init__(
        self,
        load: int,
        dist_sum: float,
        prefix_load: List[int],
        prefix_dep: List[float],
        suffix_latest: List[float],
    ) -> None:
        self.load = load
        self.dist_sum = dist_sum
        self.prefix_load = prefix_load
        self.prefix_dep = prefix_dep
        self.suffix_latest = suffix_latest


class CVRPTWProblem:
    """Capacitated VRP with hard Time Windows and fleet fixed cost."""

    name = "cvrptw"

    def __init__(
        self,
        coords: Sequence[Tuple[float, float]],
        demands: Sequence[int],
        time_windows: Sequence[Tuple[float, float]],
        service_times: Sequence[float],
        capacity: int,
        vehicle_fixed_cost: float = 100.0,
    ) -> None:
        self.coords: List[Tuple[float, float]] = [(float(x), float(y)) for x, y in coords]
        self.demands: List[int] = [int(d) for d in demands]
        self.time_windows: List[Tuple[float, float]] = [(float(a), float(b)) for a, b in time_windows]
        self.ready: List[float] = [tw[0] for tw in self.time_windows]
        self.due: List[float] = [tw[1] for tw in self.time_windows]
        self.service_times: List[float] = [float(s) for s in service_times]
        self.capacity: int = int(capacity)
        self.vehicle_fixed_cost: float = float(vehicle_fixed_cost)
        self.n_nodes: int = len(self.coords)
        self.n_customers: int = max(0, self.n_nodes - 1)
        self.depot_due: float = self.time_windows[0][1] if self.time_windows else 0.0

        self.dist: List[List[float]] = [
            [
                math.hypot(
                    self.coords[i][0] - self.coords[j][0],
                    self.coords[i][1] - self.coords[j][1],
                )
                for j in range(self.n_nodes)
            ]
            for i in range(self.n_nodes)
        ]

    @classmethod
    def generate(cls, n_customers: int = 60, seed: int = 101) -> "CVRPTWProblem":
        """Generate a realistic clustered + random CVRPTW instance guaranteed feasible."""
        rng = random.Random(seed)
        depot = (50.0, 50.0)
        depot_due = 480.0
        capacity = 120

        n_clusters = 5
        centers = [(rng.uniform(12.0, 88.0), rng.uniform(12.0, 88.0)) for _ in range(n_clusters)]

        coords: List[Tuple[float, float]] = [depot]
        demands: List[int] = [0]
        time_windows: List[Tuple[float, float]] = [(0.0, depot_due)]
        service_times: List[float] = [0.0]

        for idx in range(1, n_customers + 1):
            if idx % 3 == 0:
                x = rng.uniform(5.0, 95.0)
                y = rng.uniform(5.0, 95.0)
            else:
                cx, cy = centers[idx % n_clusters]
                x = min(98.0, max(2.0, cx + rng.gauss(0.0, 10.0)))
                y = min(98.0, max(2.0, cy + rng.gauss(0.0, 10.0)))

            d_depot = math.hypot(x - depot[0], y - depot[1])
            service = float(rng.choice([8, 10, 12, 15]))
            demand = rng.randint(8, 32)

            earliest_possible = d_depot + 5.0
            latest_start = depot_due - service - d_depot - 5.0
            center_time = rng.uniform(earliest_possible, max(earliest_possible + 1.0, latest_start))
            half_width = rng.uniform(35.0, 85.0)
            ready = max(d_depot, center_time - half_width)
            due = min(depot_due - service - d_depot, center_time + half_width)
            if due < ready:
                ready = d_depot
                due = max(ready, depot_due - service - d_depot)

            coords.append((round(x, 3), round(y, 3)))
            demands.append(demand)
            time_windows.append((round(ready, 2), round(due, 2)))
            service_times.append(service)

        return cls(
            coords=coords,
            demands=demands,
            time_windows=time_windows,
            service_times=service_times,
            capacity=capacity,
            vehicle_fixed_cost=100.0,
        )

    @classmethod
    def from_instance_dict(cls, data: Dict[str, Any]) -> "CVRPTWProblem":
        return cls(
            coords=[tuple(c) for c in data["coords"]],
            demands=data["demands"],
            time_windows=[tuple(tw) for tw in data["time_windows"]],
            service_times=data["service_times"],
            capacity=int(data["capacity"]),
            vehicle_fixed_cost=float(data.get("vehicle_fixed_cost", 100.0)),
        )

    def to_instance_dict(self) -> Dict[str, Any]:
        return {
            "problem": self.name,
            "capacity": self.capacity,
            "vehicle_fixed_cost": self.vehicle_fixed_cost,
            "coords": [list(c) for c in self.coords],
            "demands": list(self.demands),
            "time_windows": [list(tw) for tw in self.time_windows],
            "service_times": list(self.service_times),
        }

    def clone_solution(self, solution: List[List[int]]) -> List[List[int]]:
        return [list(r) for r in solution]

    def _build_meta(self, route: Sequence[int]) -> Optional[_CVRPTWRouteMeta]:
        """Compute exact forward departure, load, and backward latest-start arrays."""
        m = len(route)
        if m == 0:
            return _CVRPTWRouteMeta(0, 0.0, [0], [0.0], [self.depot_due])

        dist = self.dist
        dem = self.demands
        ready = self.ready
        due = self.due
        srv = self.service_times
        cap = self.capacity

        prefix_load = [0] * (m + 1)
        prefix_dep = [0.0] * (m + 1)
        load = 0
        t = 0.0
        prev = 0
        total_dist = 0.0

        for k in range(m):
            c = route[k]
            load += dem[c]
            if load > cap:
                return None
            prefix_load[k + 1] = load
            d = dist[prev][c]
            total_dist += d
            arr = t + d
            if arr > due[c] + 1e-9:
                return None
            rc = ready[c]
            t = (rc if arr < rc else arr) + srv[c]
            prefix_dep[k + 1] = t
            prev = c

        back = dist[prev][0]
        total_dist += back
        if t + back > self.depot_due + 1e-9:
            return None

        suffix_latest = [0.0] * (m + 1)
        suffix_latest[m] = self.depot_due
        nxt = 0
        for k in range(m - 1, -1, -1):
            u = route[k]
            lim = suffix_latest[k + 1] - dist[u][nxt] - srv[u]
            du = due[u]
            suffix_latest[k] = du if du < lim else lim
            nxt = u

        return _CVRPTWRouteMeta(load, total_dist, prefix_load, prefix_dep, suffix_latest)

    def _insert_delta_o1(
        self, route: Sequence[int], meta: _CVRPTWRouteMeta, cust: int, pos: int
    ) -> Optional[float]:
        """Exact O(1) feasibility check and travel-distance delta for inserting cust at pos."""
        if meta.load + self.demands[cust] > self.capacity:
            return None
        m = len(route)
        prev = 0 if pos == 0 else route[pos - 1]
        nxt = 0 if pos == m else route[pos]
        d_pc = self.dist[prev][cust]
        arr = meta.prefix_dep[pos] + d_pc
        if arr > self.due[cust] + 1e-9:
            return None
        rc = self.ready[cust]
        dep = (rc if arr < rc else arr) + self.service_times[cust]
        d_cn = self.dist[cust][nxt]
        if dep + d_cn > meta.suffix_latest[pos] + 1e-9:
            return None
        return d_pc + d_cn - self.dist[prev][nxt]

    def _best_pos_in_route(
        self, route: Sequence[int], meta: _CVRPTWRouteMeta, cust: int
    ) -> Tuple[float, int]:
        """Find minimum-delta feasible insertion position inside one route in O(len(route))."""
        if meta.load + self.demands[cust] > self.capacity:
            return 1e18, -1
        m = len(route)
        dist = self.dist
        pdep = meta.prefix_dep
        slat = meta.suffix_latest
        dc = self.due[cust]
        rc = self.ready[cust]
        sc = self.service_times[cust]
        dist_c = dist[cust]

        best_delta = 1e18
        best_pos = -1
        for pos in range(m + 1):
            prev = 0 if pos == 0 else route[pos - 1]
            nxt = 0 if pos == m else route[pos]
            d_pc = dist[prev][cust]
            arr = pdep[pos] + d_pc
            if arr > dc + 1e-9:
                # Departure times are monotonically non-decreasing; early exit!
                break
            dep = (rc if arr < rc else arr) + sc
            d_cn = dist_c[nxt]
            if dep + d_cn <= slat[pos] + 1e-9:
                delta = d_pc + d_cn - dist[prev][nxt]
                if delta < best_delta:
                    best_delta = delta
                    best_pos = pos
        return best_delta, best_pos

    def _route_feasible_distance(self, route: Sequence[int]) -> Optional[float]:
        """Return total travel distance if route satisfies capacity and time windows, else None."""
        if not route:
            return 0.0
        load = 0
        t = 0.0
        prev = 0
        total_dist = 0.0
        dist = self.dist
        demands = self.demands
        ready = self.ready
        due = self.due
        srv = self.service_times
        cap = self.capacity

        for cust in route:
            load += demands[cust]
            if load > cap:
                return None
            d = dist[prev][cust]
            total_dist += d
            arrival = t + d
            if arrival > due[cust] + 1e-9:
                return None
            rc = ready[cust]
            t = (rc if arrival < rc else arrival) + srv[cust]
            prev = cust

        back = dist[prev][0]
        total_dist += back
        if t + back > self.depot_due + 1e-9:
            return None
        return total_dist

    def _slice_feasible_from(
        self, start_time: float, prev_node: int, nodes: Sequence[int], end_limit: float, end_node: int
    ) -> Optional[float]:
        """Verify sub-sequence feasibility starting from (start_time, prev_node) to end_node."""
        dist = self.dist
        ready = self.ready
        due = self.due
        srv = self.service_times
        t = start_time
        prev = prev_node
        d_sum = 0.0
        for u in nodes:
            d = dist[prev][u]
            d_sum += d
            arr = t + d
            if arr > due[u] + 1e-9:
                return None
            ru = ready[u]
            t = (ru if arr < ru else arr) + srv[u]
            prev = u
        d_end = dist[prev][end_node]
        d_sum += d_end
        if t + d_end > end_limit + 1e-9:
            return None
        return d_sum

    def objective(self, solution: List[List[int]]) -> float:
        non_empty = [r for r in solution if r]
        total_dist = 0.0
        dist = self.dist
        for r in non_empty:
            prev = 0
            for c in r:
                total_dist += dist[prev][c]
                prev = c
            total_dist += dist[prev][0]
        return self.vehicle_fixed_cost * len(non_empty) + total_dist

    def guidance_cost(self, solution: List[List[int]]) -> float:
        return self.objective(solution)

    def verify(self, solution: List[List[int]]) -> FeasibilityResult:
        """Independent zero-tolerance constraint verification (no cached metadata)."""
        violations: List[str] = []
        seen: Dict[int, int] = {}
        total_dist = 0.0
        non_empty_routes = 0

        for r_idx, route in enumerate(solution):
            if not route:
                continue
            non_empty_routes += 1
            load = 0
            t = 0.0
            prev = 0
            for cust in route:
                if not (1 <= cust <= self.n_customers):
                    violations.append(f"Route {r_idx}: invalid customer id {cust}")
                    continue
                seen[cust] = seen.get(cust, 0) + 1
                load += self.demands[cust]
                d = self.dist[prev][cust]
                total_dist += d
                arrival = t + d
                ready, due = self.time_windows[cust]
                if arrival > due + 1e-7:
                    violations.append(
                        f"Route {r_idx}: customer {cust} arrived {arrival:.2f} > due {due:.2f}"
                    )
                t = max(arrival, ready) + self.service_times[cust]
                prev = cust

            if load > self.capacity:
                violations.append(f"Route {r_idx}: load {load} > capacity {self.capacity}")
            back = self.dist[prev][0]
            total_dist += back
            if t + back > self.depot_due + 1e-7:
                violations.append(
                    f"Route {r_idx}: depot return {t + back:.2f} > depot_due {self.depot_due:.2f}"
                )

        missing = [c for c in range(1, self.n_customers + 1) if c not in seen]
        dups = [c for c, cnt in seen.items() if cnt > 1]
        if missing:
            violations.append(f"Missing customers: {missing[:10]} (total {len(missing)})")
        if dups:
            violations.append(f"Duplicate customers: {dups[:10]}")

        obj = self.vehicle_fixed_cost * non_empty_routes + total_dist
        return FeasibilityResult(
            feasible=len(violations) == 0,
            objective_value=obj,
            violations=tuple(violations),
            metrics={
                "num_vehicles": non_empty_routes,
                "total_distance": round(total_dist, 4),
            },
        )

    def initial_solution(self, rng: random.Random) -> List[List[int]]:
        """Standard Nearest-Feasible-Neighbor greedy baseline."""
        unvisited = set(range(1, self.n_customers + 1))
        routes: List[List[int]] = []

        while unvisited:
            route: List[int] = []
            curr = 0
            while True:
                best_c = None
                best_d = 1e18
                for c in sorted(unvisited):
                    d = self.dist[curr][c]
                    if d < best_d:
                        trial = route + [c]
                        if self._route_feasible_distance(trial) is not None:
                            best_d = d
                            best_c = c
                if best_c is None:
                    break
                route.append(best_c)
                unvisited.remove(best_c)
                curr = best_c

            if not route:
                c = min(unvisited)
                route = [c]
                unvisited.remove(c)
            routes.append(route)
        return routes

    # --- Destroy operators ---

    def _safe_q(self, frac: float) -> int:
        if self.n_customers <= 1:
            return self.n_customers
        return max(1, min(self.n_customers - 1, max(2 if self.n_customers >= 4 else 1, int(round(self.n_customers * frac)))))

    def _destroy_random(
        self, sol: List[List[int]], frac: float, rng: random.Random
    ) -> Tuple[List[List[int]], List[int]]:
        q = self._safe_q(frac)
        if q == 0:
            return self.clone_solution(sol), []
        removed = rng.sample(range(1, self.n_customers + 1), q)
        rem_set = set(removed)
        partial = [[c for c in r if c not in rem_set] for r in sol]
        partial = [r for r in partial if r]
        return partial, removed

    def _destroy_shaw(
        self, sol: List[List[int]], frac: float, rng: random.Random
    ) -> Tuple[List[List[int]], List[int]]:
        q = self._safe_q(frac)
        if q == 0:
            return self.clone_solution(sol), []
        seed_c = rng.randint(1, self.n_customers)
        removed = [seed_c]
        rem_set = {seed_c}
        pool = [c for c in range(1, self.n_customers + 1) if c != seed_c]
        dist = self.dist
        ready = self.ready
        due = self.due
        dem = self.demands

        while len(removed) < q and pool:
            ref = removed[rng.randrange(len(removed))]
            r_ref = ready[ref]
            d_ref = due[ref]
            dem_ref = dem[ref]
            d_row = dist[ref]
            scored = [
                (
                    d_row[c]
                    + 0.35 * (abs(r_ref - ready[c]) + abs(d_ref - due[c]))
                    + 0.60 * abs(dem_ref - dem[c]),
                    c,
                )
                for c in pool
            ]
            scored.sort(key=lambda x: x[0])
            pick_idx = int((rng.random() ** 3.0) * len(scored))
            chosen = scored[min(pick_idx, len(scored) - 1)][1]
            removed.append(chosen)
            rem_set.add(chosen)
            pool.remove(chosen)

        partial = [[c for c in r if c not in rem_set] for r in sol]
        partial = [r for r in partial if r]
        return partial, removed

    def _destroy_worst(
        self, sol: List[List[int]], frac: float, rng: random.Random
    ) -> Tuple[List[List[int]], List[int]]:
        q = self._safe_q(frac)
        if q == 0:
            return self.clone_solution(sol), []
        savings: List[Tuple[float, int]] = []
        dist = self.dist
        for r in sol:
            m = len(r)
            for idx, c in enumerate(r):
                prev_n = 0 if idx == 0 else r[idx - 1]
                next_n = 0 if idx == m - 1 else r[idx + 1]
                detour = dist[prev_n][c] + dist[c][next_n] - dist[prev_n][next_n]
                if m == 1:
                    detour += self.vehicle_fixed_cost
                savings.append((detour, c))
        savings.sort(key=lambda x: x[0], reverse=True)

        removed: List[int] = []
        avail = [c for _, c in savings]
        while len(removed) < q and avail:
            idx = int((rng.random() ** 2.5) * len(avail))
            removed.append(avail.pop(min(idx, len(avail) - 1)))

        rem_set = set(removed)
        partial = [[c for c in r if c not in rem_set] for r in sol]
        partial = [r for r in partial if r]
        return partial, removed

    def _destroy_route(
        self, sol: List[List[int]], frac: float, rng: random.Random
    ) -> Tuple[List[List[int]], List[int]]:
        """Fleet-reduction ruin: dissolve 1-3 lowest-load/shortest routes."""
        routes = [list(r) for r in sol if r]
        if not routes:
            return [], []
        routes.sort(key=lambda r: (len(r), sum(self.demands[c] for c in r)))
        if len(routes) <= 2:
            n_rem = 1
        elif len(routes) <= 6:
            n_rem = 1 if rng.random() < 0.55 else 2
        else:
            n_rem = 2 if rng.random() < 0.70 else 3
        removed: List[int] = []
        for _ in range(min(n_rem, len(routes))):
            pick = int((rng.random() ** 2.2) * len(routes))
            r = routes.pop(min(pick, len(routes) - 1))
            removed.extend(r)
        return routes, removed

    # --- Repair operators (O(1) Savelsbergh slack insertion!) ---

    def _best_insertions_o1(
        self,
        routes: List[List[int]],
        metas: List[_CVRPTWRouteMeta],
        cust: int,
    ) -> List[Tuple[float, int, int]]:
        options: List[Tuple[float, int, int]] = []
        for r_idx in range(len(routes)):
            delta, pos = self._best_pos_in_route(routes[r_idx], metas[r_idx], cust)
            if pos >= 0:
                options.append((delta, r_idx, pos))
        new_route_cost = self.vehicle_fixed_cost + self.dist[0][cust] + self.dist[cust][0]
        options.append((new_route_cost, -1, 0))
        options.sort(key=lambda x: x[0])
        return options

    def _init_routes_and_metas(
        self, partial: List[List[int]]
    ) -> Tuple[List[List[int]], List[_CVRPTWRouteMeta]]:
        routes: List[List[int]] = []
        metas: List[_CVRPTWRouteMeta] = []
        for r in partial:
            if not r:
                continue
            m = self._build_meta(r)
            if m is not None:
                routes.append(list(r))
                metas.append(m)
            else:
                # Never drop customers even if partial contained an odd route.
                routes.append(list(r))
                metas.append(_CVRPTWRouteMeta(sum(self.demands[c] for c in r), 0.0, [0], [0.0], [self.depot_due]))
        return routes, metas

    def _repair_greedy(
        self, partial: List[List[int]], removed: List[int], rng: random.Random
    ) -> List[List[int]]:
        routes, metas = self._init_routes_and_metas(partial)
        order = sorted(
            removed,
            key=lambda c: (self.due[c] - self.ready[c], self.ready[c], -self.demands[c]),
        )
        for cust in order:
            opts = self._best_insertions_o1(routes, metas, cust)
            _, r_idx, pos = opts[0]
            if r_idx == -1:
                routes.append([cust])
                metas.append(self._build_meta([cust]))  # type: ignore[arg-type]
            else:
                routes[r_idx].insert(pos, cust)
                metas[r_idx] = self._build_meta(routes[r_idx])  # type: ignore[assignment]
        return routes

    def _repair_regret_k(
        self, partial: List[List[int]], removed: List[int], k: int = 2
    ) -> List[List[int]]:
        routes, metas = self._init_routes_and_metas(partial)
        remaining = list(removed)
        # Cache insertion options per (cust, r_idx) — only invalidated on the ONE route modified!
        cache: Dict[int, Dict[int, Tuple[float, int]]] = {}
        for cust in remaining:
            d: Dict[int, Tuple[float, int]] = {}
            for r_idx in range(len(routes)):
                delta, pos = self._best_pos_in_route(routes[r_idx], metas[r_idx], cust)
                if pos >= 0:
                    d[r_idx] = (delta, pos)
            cache[cust] = d

        new_cost_map = {
            c: self.vehicle_fixed_cost + self.dist[0][c] + self.dist[c][0] for c in remaining
        }

        while remaining:
            best_cust_idx = 0
            best_regret = -1e18
            best_choice: Tuple[float, int, int] = (0.0, -1, 0)

            for i, cust in enumerate(remaining):
                opts = [(delta, r_idx, pos) for r_idx, (delta, pos) in cache[cust].items()]
                opts.append((new_cost_map[cust], -1, 0))
                opts.sort(key=lambda x: x[0])
                first_c = opts[0][0]
                regret = 0.0
                top = min(k, len(opts))
                for m_idx in range(1, top):
                    regret += opts[m_idx][0] - first_c
                if top < k:
                    regret += (k - top) * self.vehicle_fixed_cost
                if regret > best_regret or (
                    abs(regret - best_regret) < 1e-9 and first_c < best_choice[0]
                ):
                    best_regret = regret
                    best_cust_idx = i
                    best_choice = opts[0]

            cust = remaining.pop(best_cust_idx)
            del cache[cust]
            _, r_idx, pos = best_choice
            if r_idx == -1:
                new_idx = len(routes)
                routes.append([cust])
                new_meta = self._build_meta([cust])
                metas.append(new_meta)  # type: ignore[arg-type]
                changed_idx = new_idx
            else:
                routes[r_idx].insert(pos, cust)
                metas[r_idx] = self._build_meta(routes[r_idx])  # type: ignore[assignment]
                changed_idx = r_idx

            # Incremental cache update: ONLY recompute for changed_idx!
            chg_r = routes[changed_idx]
            chg_m = metas[changed_idx]
            if chg_m is not None:
                for rem_c in remaining:
                    delta, npos = self._best_pos_in_route(chg_r, chg_m, rem_c)
                    if npos >= 0:
                        cache[rem_c][changed_idx] = (delta, npos)
                    else:
                        cache[rem_c].pop(changed_idx, None)
        return routes

    def _repair_regret2(
        self, partial: List[List[int]], removed: List[int], rng: random.Random
    ) -> List[List[int]]:
        return self._repair_regret_k(partial, removed, k=2)

    def _repair_regret3(
        self, partial: List[List[int]], removed: List[int], rng: random.Random
    ) -> List[List[int]]:
        return self._repair_regret_k(partial, removed, k=3)

    def _repair_randomized(
        self, partial: List[List[int]], removed: List[int], rng: random.Random
    ) -> List[List[int]]:
        routes, metas = self._init_routes_and_metas(partial)
        order = list(removed)
        rng.shuffle(order)
        for cust in order:
            opts = self._best_insertions_o1(routes, metas, cust)
            top_k = min(3, len(opts))
            pick = 0 if rng.random() < 0.72 else rng.randrange(top_k)
            _, r_idx, pos = opts[pick]
            if r_idx == -1:
                routes.append([cust])
                metas.append(self._build_meta([cust]))  # type: ignore[arg-type]
            else:
                routes[r_idx].insert(pos, cust)
                metas[r_idx] = self._build_meta(routes[r_idx])  # type: ignore[assignment]
        return routes

    def destroy_operators(self) -> Sequence[Tuple[str, DestroyOperator]]:
        return [
            ("cvrptw_random", self._destroy_random),
            ("cvrptw_shaw", self._destroy_shaw),
            ("cvrptw_worst", self._destroy_worst),
            ("cvrptw_route", self._destroy_route),
        ]

    def repair_operators(self) -> Sequence[Tuple[str, RepairOperator]]:
        return [
            ("cvrptw_regret2", self._repair_regret2),
            ("cvrptw_regret3", self._repair_regret3),
            ("cvrptw_greedy", self._repair_greedy),
            ("cvrptw_randomized", self._repair_randomized),
        ]

    def _try_eliminate_route(
        self, routes: List[List[int]], metas: List[_CVRPTWRouteMeta], target_idx: int
    ) -> Optional[Tuple[List[List[int]], List[_CVRPTWRouteMeta]]]:
        """Attempt to dissolve routes[target_idx] into remaining routes (saves vehicle_fixed_cost)."""
        victim = routes[target_idx]
        if not victim:
            return None
        cand_routes = [list(r) for i, r in enumerate(routes) if i != target_idx]
        cand_metas = [metas[i] for i in range(len(routes)) if i != target_idx]

        # Try tightest-time-window-first direct insertion + 1-level ejection fallback.
        pending = sorted(victim, key=lambda c: (self.due[c] - self.ready[c], -self.demands[c]))
        while pending:
            # Pick customer with fewest feasible routes (MRV heuristic).
            best_i = -1
            best_cnt = 10**9
            best_place: Tuple[float, int, int] = (1e18, -1, -1)
            for i, cust in enumerate(pending):
                cnt = 0
                loc_best = (1e18, -1, -1)
                for r_idx in range(len(cand_routes)):
                    delta, pos = self._best_pos_in_route(cand_routes[r_idx], cand_metas[r_idx], cust)
                    if pos >= 0:
                        cnt += 1
                        if delta < loc_best[0]:
                            loc_best = (delta, r_idx, pos)
                if cnt < best_cnt:
                    best_cnt = cnt
                    best_i = i
                    best_place = loc_best
                if cnt == 0:
                    break

            cust = pending.pop(best_i)
            if best_cnt > 0:
                _, r_idx, pos = best_place
                cand_routes[r_idx].insert(pos, cust)
                cand_metas[r_idx] = self._build_meta(cand_routes[r_idx])  # type: ignore[assignment]
                continue

            # 1-level ejection: kick one item out of another route so cust fits, then relocate ejected.
            ejected_ok = False
            for r_idx in range(len(cand_routes)):
                r = cand_routes[r_idx]
                for e_pos in range(len(r)):
                    ej = r[e_pos]
                    if cand_metas[r_idx].load - self.demands[ej] + self.demands[cust] > self.capacity:
                        continue
                    r_wo = r[:e_pos] + r[e_pos + 1 :]
                    m_wo = self._build_meta(r_wo)
                    if m_wo is None:
                        continue
                    _, ins_pos = self._best_pos_in_route(r_wo, m_wo, cust)
                    if ins_pos < 0:
                        continue
                    # Now check if ejected customer `ej` fits in any third route.
                    for r2_idx in range(len(cand_routes)):
                        if r2_idx == r_idx:
                            continue
                        _, ej_pos = self._best_pos_in_route(cand_routes[r2_idx], cand_metas[r2_idx], ej)
                        if ej_pos >= 0:
                            r_new = r_wo[:ins_pos] + [cust] + r_wo[ins_pos:]
                            m_new = self._build_meta(r_new)
                            r2_new = cand_routes[r2_idx][:ej_pos] + [ej] + cand_routes[r2_idx][ej_pos:]
                            m2_new = self._build_meta(r2_new)
                            if m_new is not None and m2_new is not None:
                                cand_routes[r_idx] = r_new
                                cand_metas[r_idx] = m_new
                                cand_routes[r2_idx] = r2_new
                                cand_metas[r2_idx] = m2_new
                                ejected_ok = True
                                break
                    if ejected_ok:
                        break
                if ejected_ok:
                    break
            if not ejected_ok:
                return None

        return cand_routes, cand_metas

    def local_search(
        self, solution: List[List[int]], rng: random.Random, deadline: float
    ) -> List[List[int]]:
        """Fast Savelsbergh O(1) intra 2-opt/Or-opt + inter Relocate/Swap/2-opt* + fleet squeeze."""
        routes, metas = self._init_routes_and_metas(solution)
        if not routes:
            return []
        dist = self.dist

        # 0. Try direct fleet-size reduction on shortest/lightest routes (huge fixed-cost win!).
        if len(routes) >= 2 and time.perf_counter() < deadline:
            squeezed = True
            while squeezed and len(routes) >= 2 and time.perf_counter() < deadline:
                squeezed = False
                order = sorted(range(len(routes)), key=lambda i: (len(routes[i]), metas[i].load))
                for idx in order[: min(4, len(order))]:
                    if time.perf_counter() >= deadline:
                        break
                    if len(routes[idx]) <= 6:
                        res = self._try_eliminate_route(routes, metas, idx)
                        if res is not None:
                            routes, metas = res
                            squeezed = True
                            break

        # 1. Intra-route 2-opt & Or-opt (using prefix/suffix boundary checks!)
        for r_idx in range(len(routes)):
            if time.perf_counter() >= deadline:
                return routes
            r = routes[r_idx]
            meta = metas[r_idx]
            improved = True
            while improved and len(r) >= 3 and time.perf_counter() < deadline:
                improved = False
                n = len(r)
                pdep = meta.prefix_dep
                slat = meta.suffix_latest
                # 2-opt reversal (quick distance-gain filter before checking time feasibility!)
                for i in range(n - 1):
                    prev_i = 0 if i == 0 else r[i - 1]
                    ri = r[i]
                    for j in range(i + 1, n):
                        rj = r[j]
                        nxt_j = 0 if j == n - 1 else r[j + 1]
                        old_edge = dist[prev_i][ri] + dist[rj][nxt_j]
                        new_edge = dist[prev_i][rj] + dist[ri][nxt_j]
                        # Distance filter for symmetric distances (skip non-improving reversals quickly)
                        if new_edge >= old_edge - 1e-7:
                            continue
                        rev = r[i : j + 1][::-1]
                        if self._slice_feasible_from(pdep[i], prev_i, rev, slat[j + 1], nxt_j) is not None:
                            r = r[:i] + rev + r[j + 1 :]
                            new_m = self._build_meta(r)
                            if new_m is not None:
                                routes[r_idx] = r
                                metas[r_idx] = new_m
                                meta = new_m
                                pdep = meta.prefix_dep
                                slat = meta.suffix_latest
                                improved = True
                                break
                    if improved:
                        break
                if improved:
                    continue

                # Or-opt (chain length 1 or 2)
                for seg_len in (1, 2):
                    if n <= seg_len + 1:
                        continue
                    for i in range(n - seg_len + 1):
                        prev_i = 0 if i == 0 else r[i - 1]
                        seg_first = r[i]
                        seg_last = r[i + seg_len - 1]
                        after_i = 0 if i + seg_len == n else r[i + seg_len]
                        rem_gain = dist[prev_i][seg_first] + dist[seg_last][after_i] - dist[prev_i][after_i]
                        seg = r[i : i + seg_len]
                        rest = r[:i] + r[i + seg_len :]
                        for pos in range(len(rest) + 1):
                            if pos == i:
                                continue
                            p_node = 0 if pos == 0 else rest[pos - 1]
                            n_node = 0 if pos == len(rest) else rest[pos]
                            ins_cost = dist[p_node][seg_first] + dist[seg_last][n_node] - dist[p_node][n_node]
                            if ins_cost >= rem_gain - 1e-7:
                                continue
                            cand = rest[:pos] + seg + rest[pos:]
                            new_m = self._build_meta(cand)
                            if new_m is not None:
                                r = cand
                                routes[r_idx] = r
                                metas[r_idx] = new_m
                                meta = new_m
                                improved = True
                                break
                        if improved:
                            break
                    if improved:
                        break

        # 2. Inter-route Relocate, 2-opt* (tail exchange!), and 1-1 Swap
        improved_inter = True
        passes = 0
        while improved_inter and passes < 5 and time.perf_counter() < deadline:
            improved_inter = False
            passes += 1

            # 2a. O(1) 2-opt* inter-route tail exchange (also merges routes when one side becomes empty!)
            n_r = len(routes)
            for r1_idx in range(n_r):
                if time.perf_counter() >= deadline or improved_inter:
                    break
                r1 = routes[r1_idx]
                m1 = metas[r1_idx]
                len1 = len(r1)
                for r2_idx in range(r1_idx + 1, n_r):
                    r2 = routes[r2_idx]
                    m2 = metas[r2_idx]
                    len2 = len(r2)
                    best_star: Optional[Tuple[int, int, float]] = None
                    best_gain = 1e-7
                    for i in range(len1 + 1):
                        l1_pre = m1.prefix_load[i]
                        l1_suf = m1.load - l1_pre
                        p1 = 0 if i == 0 else r1[i - 1]
                        n1 = 0 if i == len1 else r1[i]
                        d_p1n1 = dist[p1][n1]
                        dep1 = m1.prefix_dep[i]
                        lat1 = m1.suffix_latest[i]
                        for j in range(len2 + 1):
                            if (i == 0 and j == 0) or (i == len1 and j == len2):
                                continue
                            l2_pre = m2.prefix_load[j]
                            if l1_pre + (m2.load - l2_pre) > self.capacity:
                                continue
                            if l2_pre + l1_suf > self.capacity:
                                continue
                            p2 = 0 if j == 0 else r2[j - 1]
                            n2 = 0 if j == len2 else r2[j]
                            # Fixed cost bonus if swap empties one of the two routes!
                            empties = (i == 0 and j == len2) or (j == 0 and i == len1)
                            fixed_bonus = self.vehicle_fixed_cost if empties else 0.0
                            gain = fixed_bonus + (d_p1n1 + dist[p2][n2]) - (dist[p1][n2] + dist[p2][n1])
                            if gain <= best_gain:
                                continue
                            if dep1 + dist[p1][n2] > m2.suffix_latest[j] + 1e-9:
                                continue
                            if m2.prefix_dep[j] + dist[p2][n1] > lat1 + 1e-9:
                                continue
                            best_gain = gain
                            best_star = (i, j, gain)
                    if best_star is not None:
                        i, j, _ = best_star
                        nr1 = r1[:i] + r2[j:]
                        nr2 = r2[:j] + r1[i:]
                        routes[r1_idx] = nr1
                        routes[r2_idx] = nr2
                        nm1 = self._build_meta(nr1)
                        nm2 = self._build_meta(nr2)
                        if nm1 is not None and nm2 is not None:
                            metas[r1_idx] = nm1
                            metas[r2_idx] = nm2
                            improved_inter = True
                            break
                        routes[r1_idx] = r1
                        routes[r2_idx] = r2

            if improved_inter:
                keep = [(r, m) for r, m in zip(routes, metas) if r]
                routes = [r for r, _ in keep]
                metas = [m for _, m in keep]
                continue

            # 2b. O(1) Inter-route Relocate
            for r1_idx in range(len(routes)):
                if time.perf_counter() >= deadline or improved_inter:
                    break
                r1 = routes[r1_idx]
                m1 = metas[r1_idx]
                if not r1:
                    continue
                for i, cust in enumerate(r1):
                    prev1 = 0 if i == 0 else r1[i - 1]
                    nxt1 = 0 if i == len(r1) - 1 else r1[i + 1]
                    # O(1) check that removing cust from r1 keeps r1 feasible
                    if m1.prefix_dep[i] + dist[prev1][nxt1] > m1.suffix_latest[i + 1] + 1e-9:
                        continue
                    rem_saving = dist[prev1][cust] + dist[cust][nxt1] - dist[prev1][nxt1]
                    if len(r1) == 1:
                        rem_saving += self.vehicle_fixed_cost
                    best_move = None
                    best_gain = 1e-7
                    for r2_idx in range(len(routes)):
                        if r2_idx == r1_idx or not routes[r2_idx]:
                            continue
                        delta2, pos2 = self._best_pos_in_route(routes[r2_idx], metas[r2_idx], cust)
                        if pos2 >= 0:
                            gain = rem_saving - delta2
                            if gain > best_gain:
                                best_gain = gain
                                best_move = (r2_idx, pos2)
                    if best_move is not None:
                        r2_idx, pos2 = best_move
                        nr1 = r1[:i] + r1[i + 1 :]
                        nr2 = routes[r2_idx][:pos2] + [cust] + routes[r2_idx][pos2:]
                        nm1 = self._build_meta(nr1)
                        nm2 = self._build_meta(nr2)
                        if nm1 is not None and nm2 is not None:
                            routes[r1_idx] = nr1
                            metas[r1_idx] = nm1
                            routes[r2_idx] = nr2
                            metas[r2_idx] = nm2
                            improved_inter = True
                            break

            if improved_inter:
                keep = [(r, m) for r, m in zip(routes, metas) if r]
                routes = [r for r, _ in keep]
                metas = [m for _, m in keep]
                continue

            # 2c. O(1)-filtered Inter-route 1-1 Swap
            n_r = len(routes)
            for r1_idx in range(n_r):
                if time.perf_counter() >= deadline or improved_inter:
                    break
                r1 = routes[r1_idx]
                m1 = metas[r1_idx]
                len1 = len(r1)
                for r2_idx in range(r1_idx + 1, n_r):
                    r2 = routes[r2_idx]
                    m2 = metas[r2_idx]
                    len2 = len(r2)
                    for i in range(len1):
                        c1 = r1[i]
                        p1 = 0 if i == 0 else r1[i - 1]
                        n1 = 0 if i == len1 - 1 else r1[i + 1]
                        old1 = dist[p1][c1] + dist[c1][n1]
                        d_c1 = self.demands[c1]
                        dep1 = m1.prefix_dep[i]
                        lat1 = m1.suffix_latest[i + 1]
                        for j in range(len2):
                            c2 = r2[j]
                            d_c2 = self.demands[c2]
                            if m1.load - d_c1 + d_c2 > self.capacity:
                                continue
                            if m2.load - d_c2 + d_c1 > self.capacity:
                                continue
                            p2 = 0 if j == 0 else r2[j - 1]
                            n2 = 0 if j == len2 - 1 else r2[j + 1]
                            old2 = dist[p2][c2] + dist[c2][n2]
                            new1 = dist[p1][c2] + dist[c2][n1]
                            new2 = dist[p2][c1] + dist[c1][n2]
                            if new1 + new2 >= old1 + old2 - 1e-7:
                                continue
                            # O(1) time-window check on both swapped slots!
                            a2 = dep1 + dist[p1][c2]
                            if a2 > self.due[c2] + 1e-9:
                                continue
                            dep_c2 = (self.ready[c2] if a2 < self.ready[c2] else a2) + self.service_times[c2]
                            if dep_c2 + dist[c2][n1] > lat1 + 1e-9:
                                continue
                            a1 = m2.prefix_dep[j] + dist[p2][c1]
                            if a1 > self.due[c1] + 1e-9:
                                continue
                            dep_c1 = (self.ready[c1] if a1 < self.ready[c1] else a1) + self.service_times[c1]
                            if dep_c1 + dist[c1][n2] > m2.suffix_latest[j + 1] + 1e-9:
                                continue
                            nr1 = r1[:i] + [c2] + r1[i + 1 :]
                            nr2 = r2[:j] + [c1] + r2[j + 1 :]
                            nm1 = self._build_meta(nr1)
                            nm2 = self._build_meta(nr2)
                            if nm1 is not None and nm2 is not None:
                                routes[r1_idx] = nr1
                                metas[r1_idx] = nm1
                                routes[r2_idx] = nr2
                                metas[r2_idx] = nm2
                                improved_inter = True
                                break
                        if improved_inter:
                            break
                    if improved_inter:
                        break

        return [r for r in routes if r]

    def perturb(self, solution: List[List[int]], rng: random.Random) -> List[List[int]]:
        if rng.random() < 0.50 and len(solution) >= 2:
            partial, removed = self._destroy_route(solution, 0.35, rng)
        else:
            partial, removed = self._destroy_random(solution, 0.38, rng)
        return self._repair_randomized(partial, removed, rng)

    def serialize_solution(self, solution: List[List[int]]) -> Dict[str, Any]:
        ver = self.verify(solution)
        return {
            "problem": self.name,
            "objective_value": round(ver.objective_value, 6),
            "feasible": ver.feasible,
            "routes": [list(r) for r in solution if r],
            "metrics": ver.metrics,
        }


# =============================================================================
# 2. JSSP — Job-Shop Scheduling Problem (Disjunctive Graph N5/N7 + TSAB)
# =============================================================================


class JSSPProblem:
    """Classical Job-Shop Scheduling Problem minimizing makespan C_max."""

    name = "jssp"

    def __init__(self, jobs: Sequence[Sequence[Tuple[int, int]]]) -> None:
        self.jobs: List[List[Tuple[int, int]]] = [
            [(int(m), int(p)) for m, p in job] for job in jobs
        ]
        self.n_jobs: int = len(self.jobs)
        self.n_machines: int = max((m for j in self.jobs for m, _ in j), default=-1) + 1
        self.n_ops: int = sum(len(j) for j in self.jobs)

        # Flat disjunctive graph static arrays (indexed by op_id in 0..n_ops-1).
        self.job_start: List[int] = []
        self.op_job: List[int] = []
        self.op_step: List[int] = []
        self.op_mach: List[int] = []
        self.op_proc: List[int] = []
        self.op_jp: List[int] = []
        self.op_js: List[int] = []
        oid = 0
        for j, job in enumerate(self.jobs):
            self.job_start.append(oid)
            m_len = len(job)
            for st, (mach, proc) in enumerate(job):
                self.op_job.append(j)
                self.op_step.append(st)
                self.op_mach.append(mach)
                self.op_proc.append(proc)
                self.op_jp.append(oid - 1 if st > 0 else -1)
                self.op_js.append(oid + 1 if st + 1 < m_len else -1)
                oid += 1
        self._job_rem_work: List[int] = [sum(p for _, p in job) for job in self.jobs]

    @classmethod
    def generate(cls, n_jobs: int = 12, n_machines: int = 10, seed: int = 202) -> "JSSPProblem":
        """Generate a Taillard-style JSSP instance with randomized machine routes."""
        rng = random.Random(seed)
        jobs: List[List[Tuple[int, int]]] = []
        machines = list(range(n_machines))
        for _ in range(n_jobs):
            order = list(machines)
            rng.shuffle(order)
            jobs.append([(m, rng.randint(6, 55)) for m in order])
        return cls(jobs)

    @classmethod
    def from_instance_dict(cls, data: Dict[str, Any]) -> "JSSPProblem":
        return cls([[(int(m), int(p)) for m, p in job] for job in data["jobs"]])

    def to_instance_dict(self) -> Dict[str, Any]:
        return {
            "problem": self.name,
            "n_jobs": self.n_jobs,
            "n_machines": self.n_machines,
            "jobs": [[[m, p] for m, p in job] for job in self.jobs],
        }

    def clone_solution(self, solution: List[int]) -> List[int]:
        return list(solution)

    def _seq_to_mach_seq(self, seq: Sequence[int]) -> List[List[int]]:
        """Convert job-based permutation into per-machine ordered op_id lists."""
        mach_seq: List[List[int]] = [[] for _ in range(self.n_machines)]
        job_step = [0] * self.n_jobs
        jstart = self.job_start
        op_m = self.op_mach
        for j in seq:
            st = job_step[j]
            oid = jstart[j] + st
            mach_seq[op_m[oid]].append(oid)
            job_step[j] = st + 1
        return mach_seq

    def _eval_disjunctive(
        self, mach_seq: List[List[int]]
    ) -> Optional[Tuple[int, List[int], List[int], List[int], List[int], List[int]]]:
        """Compute exact heads r[v], tails q[v], mp, ms, and makespan. Returns None if cyclic."""
        n = self.n_ops
        if n == 0:
            return 0, [], [], [], [], []
        op_jp = self.op_jp
        op_js = self.op_js
        op_proc = self.op_proc

        mp = [-1] * n
        ms = [-1] * n
        indeg = [0] * n
        for m_ops in mach_seq:
            prev = -1
            for v in m_ops:
                if prev >= 0:
                    mp[v] = prev
                    ms[prev] = v
                    indeg[v] += 1
                prev = v
        for v in range(n):
            if op_jp[v] >= 0:
                indeg[v] += 1

        # Topological forward pass computing exact heads r[v].
        stack = [v for v in range(n) if indeg[v] == 0]
        order: List[int] = []
        r = [0] * n
        while stack:
            v = stack.pop()
            order.append(v)
            end_v = r[v] + op_proc[v]
            js = op_js[v]
            if js >= 0:
                if end_v > r[js]:
                    r[js] = end_v
                d = indeg[js] - 1
                indeg[js] = d
                if d == 0:
                    stack.append(js)
            msv = ms[v]
            if msv >= 0:
                if end_v > r[msv]:
                    r[msv] = end_v
                d = indeg[msv] - 1
                indeg[msv] = d
                if d == 0:
                    stack.append(msv)

        if len(order) != n:
            return None

        cmax = max(r[v] + op_proc[v] for v in range(n))
        # Backward pass computing exact tails q[v] (longest path strictly after v to sink).
        q = [0] * n
        for v in reversed(order):
            qv = 0
            js = op_js[v]
            if js >= 0:
                cand = op_proc[js] + q[js]
                if cand > qv:
                    qv = cand
            msv = ms[v]
            if msv >= 0:
                cand = op_proc[msv] + q[msv]
                if cand > qv:
                    qv = cand
            q[v] = qv

        return cmax, r, q, mp, ms, order

    def _critical_blocks(
        self, cmax: int, r: List[int], q: List[int], mp: List[int], ms: List[int]
    ) -> List[List[int]]:
        """Extract maximal critical blocks (consecutive critical ops on same machine, len >= 2)."""
        op_proc = self.op_proc
        op_mach = self.op_mach
        op_jp = self.op_jp

        # Trace one exact critical path back from a sink op achieving cmax.
        cur = -1
        for v in range(self.n_ops):
            if r[v] + op_proc[v] == cmax:
                cur = v
                break
        if cur < 0:
            return []

        path: List[int] = []
        while cur >= 0:
            path.append(cur)
            rv = r[cur]
            jp = op_jp[cur]
            mpv = mp[cur]
            nxt = -1
            if mpv >= 0 and r[mpv] + op_proc[mpv] == rv:
                nxt = mpv
            elif jp >= 0 and r[jp] + op_proc[jp] == rv:
                nxt = jp
            cur = nxt
        path.reverse()

        blocks: List[List[int]] = []
        if not path:
            return blocks
        block = [path[0]]
        for v in path[1:]:
            if op_mach[v] == op_mach[block[-1]]:
                block.append(v)
            else:
                if len(block) >= 2:
                    blocks.append(block)
                block = [v]
        if len(block) >= 2:
            blocks.append(block)
        return blocks

    def _mach_seq_to_seq(self, mach_seq: List[List[int]], r: List[int]) -> List[int]:
        """Convert acyclic per-machine orders back into a valid job-based permutation."""
        n = self.n_ops
        op_jp = self.op_jp
        op_js = self.op_js
        op_job = self.op_job
        ms = [-1] * n
        indeg = [0] * n
        for m_ops in mach_seq:
            prev = -1
            for v in m_ops:
                if prev >= 0:
                    ms[prev] = v
                    indeg[v] += 1
                prev = v
        for v in range(n):
            if op_jp[v] >= 0:
                indeg[v] += 1

        ready = [v for v in range(n) if indeg[v] == 0]
        seq: List[int] = []
        while ready:
            # Pick ready operation with smallest earliest start time r[v] to preserve schedule.
            best_i = 0
            best_key = (r[ready[0]], op_job[ready[0]])
            for idx in range(1, len(ready)):
                v = ready[idx]
                k = (r[v], op_job[v])
                if k < best_key:
                    best_key = k
                    best_i = idx
            v = ready.pop(best_i)
            seq.append(op_job[v])
            js = op_js[v]
            if js >= 0:
                indeg[js] -= 1
                if indeg[js] == 0:
                    ready.append(js)
            msv = ms[v]
            if msv >= 0:
                indeg[msv] -= 1
                if indeg[msv] == 0:
                    ready.append(msv)
        return seq

    def _decode(
        self, seq: Sequence[int], track_critical: bool = False
    ) -> Tuple[int, List[Tuple[int, int, int, int, int]], List[int]]:
        """Decode job-based permutation into earliest-start schedule + optional critical indices."""
        job_step = [0] * self.n_jobs
        job_ready = [0] * self.n_jobs
        mach_ready = [0] * self.n_machines
        job_last_pos = [-1] * self.n_jobs
        mach_last_pos = [-1] * self.n_machines

        schedule: List[Tuple[int, int, int, int, int]] = []
        pred: List[int] = [-1] * len(seq) if track_critical else []

        makespan = 0
        makespan_pos = 0

        for pos, job in enumerate(seq):
            step = job_step[job]
            mach, proc = self.jobs[job][step]
            jr = job_ready[job]
            mr = mach_ready[mach]
            if jr >= mr:
                start = jr
                if track_critical:
                    pred[pos] = job_last_pos[job]
            else:
                start = mr
                if track_critical:
                    pred[pos] = mach_last_pos[mach]
            end = start + proc
            job_step[job] = step + 1
            job_ready[job] = end
            mach_ready[mach] = end
            if track_critical:
                job_last_pos[job] = pos
                mach_last_pos[mach] = pos
            schedule.append((job, step, mach, start, end))
            if end > makespan:
                makespan = end
                makespan_pos = pos

        crit_positions: List[int] = []
        if track_critical and seq:
            cur = makespan_pos
            while cur != -1:
                crit_positions.append(cur)
                cur = pred[cur]
            crit_positions.reverse()

        return makespan, schedule, crit_positions

    def objective(self, solution: List[int]) -> float:
        job_step = [0] * self.n_jobs
        job_ready = [0] * self.n_jobs
        mach_ready = [0] * self.n_machines
        jobs = self.jobs
        makespan = 0
        for job in solution:
            step = job_step[job]
            mach, proc = jobs[job][step]
            jr = job_ready[job]
            mr = mach_ready[mach]
            end = (jr if jr >= mr else mr) + proc
            job_step[job] = step + 1
            job_ready[job] = end
            mach_ready[mach] = end
            if end > makespan:
                makespan = end
        return float(makespan)

    def guidance_cost(self, solution: List[int]) -> float:
        """Makespan + tiny sum-of-job-completions tie-breaker."""
        job_step = [0] * self.n_jobs
        job_ready = [0] * self.n_jobs
        mach_ready = [0] * self.n_machines
        jobs = self.jobs
        makespan = 0
        for job in solution:
            step = job_step[job]
            mach, proc = jobs[job][step]
            jr = job_ready[job]
            mr = mach_ready[mach]
            end = (jr if jr >= mr else mr) + proc
            job_step[job] = step + 1
            job_ready[job] = end
            mach_ready[mach] = end
            if end > makespan:
                makespan = end
        return float(makespan) + 1e-4 * (sum(job_ready) / max(1, self.n_jobs))

    def verify(self, solution: List[int]) -> FeasibilityResult:
        """Independent machine non-overlap and job precedence checks."""
        violations: List[str] = []
        if len(solution) != self.n_ops:
            violations.append(f"Sequence length {len(solution)} != expected {self.n_ops}")
        counts = [0] * self.n_jobs
        for j in solution:
            if not (0 <= j < self.n_jobs):
                violations.append(f"Invalid job id {j}")
            else:
                counts[j] += 1
        for j, cnt in enumerate(counts):
            if cnt != len(self.jobs[j]):
                violations.append(f"Job {j}: count {cnt} != {len(self.jobs[j])}")
        if violations:
            return FeasibilityResult(False, float("inf"), tuple(violations))

        makespan, schedule, _ = self._decode(solution, track_critical=False)

        by_job: Dict[int, List[Tuple[int, int, int]]] = {j: [] for j in range(self.n_jobs)}
        by_mach: Dict[int, List[Tuple[int, int, int]]] = {m: [] for m in range(self.n_machines)}
        for job, step, mach, start, end in schedule:
            expected_m, expected_p = self.jobs[job][step]
            if mach != expected_m or (end - start) != expected_p or start < 0:
                violations.append(f"Op ({job},{step}) machine/duration mismatch")
            by_job[job].append((step, start, end))
            by_mach[mach].append((start, end, job))

        for j, ops in by_job.items():
            ops.sort(key=lambda x: x[0])
            for idx in range(1, len(ops)):
                if ops[idx][1] < ops[idx - 1][2]:
                    violations.append(f"Job {j} precedence violated at step {idx}")

        for m, intervals in by_mach.items():
            intervals.sort(key=lambda x: x[0])
            for idx in range(1, len(intervals)):
                if intervals[idx][0] < intervals[idx - 1][1]:
                    violations.append(f"Machine {m} overlap between intervals {idx-1} and {idx}")

        return FeasibilityResult(
            feasible=len(violations) == 0,
            objective_value=float(makespan),
            violations=tuple(violations),
            metrics={"makespan": makespan, "n_jobs": self.n_jobs, "n_machines": self.n_machines},
        )

    def initial_solution(self, rng: random.Random) -> List[int]:
        """Non-Delay Earliest-Start / SPT priority dispatching rule (strong JSSP baseline)."""
        next_step = [0] * self.n_jobs
        job_ready = [0] * self.n_jobs
        mach_ready = [0] * self.n_machines
        seq: List[int] = []
        for _ in range(self.n_ops):
            best_j = -1
            best_key = (10**9, 10**9, 10**9)
            for j in range(self.n_jobs):
                st = next_step[j]
                if st < len(self.jobs[j]):
                    mach, proc = self.jobs[j][st]
                    est = job_ready[j] if job_ready[j] >= mach_ready[mach] else mach_ready[mach]
                    key = (est, proc, j)
                    if key < best_key:
                        best_key = key
                        best_j = j
            st = next_step[best_j]
            mach, proc = self.jobs[best_j][st]
            start = job_ready[best_j] if job_ready[best_j] >= mach_ready[mach] else mach_ready[mach]
            end = start + proc
            job_ready[best_j] = end
            mach_ready[mach] = end
            next_step[best_j] = st + 1
            seq.append(best_j)
        return seq

    # --- Destroy operators ---

    def _safe_q(self, n: int, frac: float) -> int:
        if n <= 2:
            return n
        return max(2, min(n - 2, max(3 if n >= 6 else 2, int(round(n * frac)))))

    def _destroy_critical_block(
        self, sol: List[int], frac: float, rng: random.Random
    ) -> Tuple[List[int], List[int]]:
        n = len(sol)
        if n <= 3:
            return [], list(sol)
        _, _, crit = self._decode(sol, track_critical=True)
        q = self._safe_q(n, frac)
        if not crit:
            return self._destroy_random_segment(sol, frac, rng)
        selected_positions = set()
        rng.shuffle(crit)
        for p in crit:
            if len(selected_positions) >= q:
                break
            selected_positions.add(p)
            for offset in (-1, 1):
                nb = p + offset
                if 0 <= nb < n and len(selected_positions) < q and rng.random() < 0.5:
                    selected_positions.add(nb)
        while len(selected_positions) < q:
            selected_positions.add(rng.randrange(n))

        removed = [sol[i] for i in sorted(selected_positions)]
        partial = [sol[i] for i in range(n) if i not in selected_positions]
        return partial, removed

    def _destroy_machine_window(
        self, sol: List[int], frac: float, rng: random.Random
    ) -> Tuple[List[int], List[int]]:
        if self.n_machines <= 1 or len(sol) <= 3:
            return self._destroy_random_segment(sol, frac, rng)
        _, schedule, _ = self._decode(sol, track_critical=False)
        k_mach = max(1, min(self.n_machines - 1, int(round(self.n_machines * frac))))
        chosen_machs = set(rng.sample(range(self.n_machines), k_mach))
        removed_pos = {idx for idx, op in enumerate(schedule) if op[2] in chosen_machs}
        if not removed_pos:
            return self._destroy_random_segment(sol, frac, rng)
        removed = [sol[i] for i in sorted(removed_pos)]
        partial = [sol[i] for i in range(len(sol)) if i not in removed_pos]
        return partial, removed

    def _destroy_random_segment(
        self, sol: List[int], frac: float, rng: random.Random
    ) -> Tuple[List[int], List[int]]:
        n = len(sol)
        if n <= 3:
            return [], list(sol)
        q = self._safe_q(n, frac)
        start = rng.randint(0, n - q)
        return sol[:start] + sol[start + q :], sol[start : start + q]

    # --- Repair operators ---

    def _repair_earliest_completion(
        self, partial: List[int], removed: List[int], rng: random.Random
    ) -> List[int]:
        seq = list(partial)
        tokens = list(removed)
        rng.shuffle(tokens)
        for tok in tokens:
            m = len(seq)
            if m <= 12:
                positions = list(range(m + 1))
            else:
                step = max(1, m // 8)
                positions = list(range(0, m + 1, step))
                if m not in positions:
                    positions.append(m)
                for _ in range(4):
                    positions.append(rng.randint(0, m))
                positions = sorted(set(positions))
            best_pos = 0
            best_cost = 1e18
            for pos in positions:
                cand = seq[:pos] + [tok] + seq[pos:]
                cost = self.objective(cand)
                if cost < best_cost:
                    best_cost = cost
                    best_pos = pos
            seq.insert(best_pos, tok)
        return seq

    def _repair_remaining_work_first(
        self, partial: List[int], removed: List[int], rng: random.Random
    ) -> List[int]:
        seq = list(partial)
        rem_work = self._job_rem_work
        tokens = sorted(removed, key=lambda j: rem_work[j], reverse=True)
        for tok in tokens:
            m = len(seq)
            sample_k = min(m + 1, 10)
            positions = sorted(rng.sample(range(m + 1), sample_k))
            best_pos = positions[0]
            best_cost = 1e18
            for pos in positions:
                cand = seq[:pos] + [tok] + seq[pos:]
                cost = self.guidance_cost(cand)
                if cost < best_cost:
                    best_cost = cost
                    best_pos = pos
            seq.insert(best_pos, tok)
        return seq

    def _repair_randomized(
        self, partial: List[int], removed: List[int], rng: random.Random
    ) -> List[int]:
        seq = list(partial)
        tokens = list(removed)
        rng.shuffle(tokens)
        for tok in tokens:
            m = len(seq)
            cand_positions = [rng.randint(0, m) for _ in range(min(5, m + 1))]
            best_pos = min(
                cand_positions,
                key=lambda pos: self.objective(seq[:pos] + [tok] + seq[pos:]),
            )
            seq.insert(best_pos, tok)
        return seq

    def destroy_operators(self) -> Sequence[Tuple[str, DestroyOperator]]:
        return [
            ("jssp_critical_block", self._destroy_critical_block),
            ("jssp_machine_window", self._destroy_machine_window),
            ("jssp_random_segment", self._destroy_random_segment),
        ]

    def repair_operators(self) -> Sequence[Tuple[str, RepairOperator]]:
        return [
            ("jssp_earliest_completion", self._repair_earliest_completion),
            ("jssp_mwkr_repair", self._repair_remaining_work_first),
            ("jssp_randomized", self._repair_randomized),
        ]

    def _taillard_n5_lb(
        self, u: int, v: int, r: List[int], q: List[int], mp: List[int], ms: List[int]
    ) -> int:
        """Exact Taillard O(1) lower-bound makespan estimate for swapping adjacent (u, v)."""
        op_jp = self.op_jp
        op_js = self.op_js
        op_proc = self.op_proc
        pv = op_proc[v]
        pu = op_proc[u]

        jpv = op_jp[v]
        mpu = mp[u]
        r_v = r[jpv] + op_proc[jpv] if jpv >= 0 else 0
        if mpu >= 0:
            cand = r[mpu] + op_proc[mpu]
            if cand > r_v:
                r_v = cand
        jpu = op_jp[u]
        r_u = r_v + pv
        if jpu >= 0:
            cand = r[jpu] + op_proc[jpu]
            if cand > r_u:
                r_u = cand

        jsu = op_js[u]
        msv = ms[v]
        q_u = op_proc[jsu] + q[jsu] if jsu >= 0 else 0
        if msv >= 0:
            cand = op_proc[msv] + q[msv]
            if cand > q_u:
                q_u = cand
        jsv = op_js[v]
        q_v = pu + q_u
        if jsv >= 0:
            cand = op_proc[jsv] + q[jsv]
            if cand > q_v:
                q_v = cand

        lb1 = r_v + pv + q_v
        lb2 = r_u + pu + q_u
        return lb1 if lb1 >= lb2 else lb2

    def local_search(
        self, solution: List[int], rng: random.Random, deadline: float
    ) -> List[int]:
        """Disjunctive-graph TSAB Tabu Search using Nowicki-Smutnicki N5 + Zhang N7 moves."""
        if self.n_ops <= 2:
            return list(solution)

        mach_seq = self._seq_to_mach_seq(solution)
        ev = self._eval_disjunctive(mach_seq)
        if ev is None:
            return list(solution)
        cur_cmax, r, q, mp, ms, _ = ev

        best_cmax = cur_cmax
        best_mach_seq = [list(m_ops) for m_ops in mach_seq]
        best_r = list(r)
        orig_cmax = cur_cmax

        # Position lookup: op_id -> index inside its machine list.
        op_pos = [0] * self.n_ops
        for m_ops in mach_seq:
            for idx, v in enumerate(m_ops):
                op_pos[v] = idx
        op_mach = self.op_mach

        tabu: Dict[Tuple[int, int], int] = {}
        tenure_lo = max(4, (self.n_jobs + self.n_machines) // 3)
        tenure_hi = tenure_lo + max(5, self.n_jobs // 2)
        max_steps = min(95, max(30, 5 * self.n_jobs + 15))
        no_imp = 0

        for step in range(1, max_steps + 1):
            if step & 3 == 0 and time.perf_counter() >= deadline:
                break
            blocks = self._critical_blocks(cur_cmax, r, q, mp, ms)
            if not blocks:
                break

            # Generate candidate N5 (block head/tail swaps) + N7 (block internal->boundary shifts).
            # Each candidate: (est_lb, is_tabu, move_kind, mach, pos_a, pos_b, arc_key)
            candidates: List[Tuple[int, bool, str, int, int, int, Tuple[int, int]]] = []
            for blk in blocks:
                m = op_mach[blk[0]]
                k = len(blk)
                # N5: swap (b[0], b[1])
                u, v = blk[0], blk[1]
                pu, pv = op_pos[u], op_pos[v]
                if pv == pu + 1:
                    est = self._taillard_n5_lb(u, v, r, q, mp, ms)
                    is_t = tabu.get((v, u), 0) > step
                    candidates.append((est, is_t, "swap", m, pu, pv, (u, v)))
                # N5: swap (b[-2], b[-1])
                if k >= 3:
                    u2, v2 = blk[-2], blk[-1]
                    pu2, pv2 = op_pos[u2], op_pos[v2]
                    if pv2 == pu2 + 1:
                        est2 = self._taillard_n5_lb(u2, v2, r, q, mp, ms)
                        is_t2 = tabu.get((v2, u2), 0) > step
                        candidates.append((est2, is_t2, "swap", m, pu2, pv2, (u2, v2)))
                    # N7: shift internal ops (and b[-1]/b[0]) before head or after tail.
                    head_pos = op_pos[blk[0]]
                    tail_pos = op_pos[blk[-1]]
                    head_op = blk[0]
                    tail_op = blk[-1]
                    for inner in blk[1:-1]:
                        ip = op_pos[inner]
                        # Move inner before head_op (quick feasibility heuristic: r[inner] can lead).
                        est_h = r[head_op] + self.op_proc[inner] + self.op_proc[head_op] + q[head_op]
                        candidates.append(
                            (est_h, tabu.get((inner, head_op), 0) > step, "reloc", m, ip, head_pos, (head_op, inner))
                        )
                        # Move inner after tail_op.
                        est_t = r[tail_op] + self.op_proc[tail_op] + self.op_proc[inner] + q[inner]
                        candidates.append(
                            (est_t, tabu.get((tail_op, inner), 0) > step, "reloc", m, ip, tail_pos, (inner, tail_op))
                        )

            if not candidates:
                break

            # Sort by (estimated makespan, random tie-break) and evaluate top promising non-tabu moves.
            candidates.sort(key=lambda c: (c[0], rng.random()))
            chosen = None
            chosen_ev = None
            chosen_m_backup: Optional[Tuple[int, List[int]]] = None

            checked = 0
            for est, is_t, kind, m, pa, pb, arc_key in candidates:
                if is_t and est >= best_cmax:
                    continue
                if checked >= 12 and chosen is not None:
                    break
                m_ops = mach_seq[m]
                old_list = list(m_ops)
                if kind == "swap":
                    m_ops[pa], m_ops[pb] = m_ops[pb], m_ops[pa]
                else:
                    tok = m_ops.pop(pa)
                    m_ops.insert(pb, tok)

                trial = self._eval_disjunctive(mach_seq)
                if trial is not None:
                    tcmax = trial[0]
                    checked += 1
                    # Aspiration overrides tabu status when improving global best.
                    if not is_t or tcmax < best_cmax:
                        if chosen is None or tcmax < chosen_ev[0]:  # type: ignore[index]
                            chosen = (kind, m, pa, pb, arc_key, list(m_ops))
                            chosen_ev = trial
                            if tcmax < cur_cmax:
                                # Immediate fast accept on strong improving moves in early burst.
                                if tcmax < best_cmax:
                                    mach_seq[m] = old_list
                                    break
                mach_seq[m] = old_list

            if chosen is None or chosen_ev is None:
                break

            _, m, _, _, arc_key, new_m_ops = chosen
            mach_seq[m] = new_m_ops
            for idx, v in enumerate(new_m_ops):
                op_pos[v] = idx
            cur_cmax, r, q, mp, ms, _ = chosen_ev
            tabu[arc_key] = step + rng.randint(tenure_lo, tenure_hi)

            if cur_cmax < best_cmax:
                best_cmax = cur_cmax
                best_mach_seq = [list(x) for x in mach_seq]
                best_r = list(r)
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= 18:
                    break

        if best_cmax >= orig_cmax:
            return list(solution)
        rebuilt = self._mach_seq_to_seq(best_mach_seq, best_r)
        if len(rebuilt) == self.n_ops:
            return rebuilt
        return list(solution)

    def perturb(self, solution: List[int], rng: random.Random) -> List[int]:
        seq = list(solution)
        n = len(seq)
        if n <= 2:
            return seq
        k = max(4, n // 12)
        for _ in range(k):
            i, j = rng.sample(range(n), 2)
            seq[i], seq[j] = seq[j], seq[i]
        return seq

    def serialize_solution(self, solution: List[int]) -> Dict[str, Any]:
        ver = self.verify(solution)
        _, schedule, _ = self._decode(solution, track_critical=False)
        return {
            "problem": self.name,
            "objective_value": ver.objective_value,
            "feasible": ver.feasible,
            "sequence": list(solution),
            "schedule": [
                {"job": j, "step": st, "machine": m, "start": s, "end": e}
                for j, st, m, s, e in schedule
            ],
            "metrics": ver.metrics,
        }


# =============================================================================
# 3. MDBP — Multi-Dimensional Vector Bin Packing (Scarcity-Weighted + Ejection)
# =============================================================================


class MDBPProblem:
    """Multi-Dimensional Vector Bin Packing (e.g., 3D CPU/RAM/IO server consolidation)."""

    name = "mdbp"

    def __init__(self, items: Sequence[Sequence[int]], capacities: Sequence[int]) -> None:
        self.items: List[Tuple[int, ...]] = [tuple(int(v) for v in it) for it in items]
        self.capacities: Tuple[int, ...] = tuple(max(1, int(c)) for c in capacities)
        self.n_items: int = len(self.items)
        self.n_dims: int = len(self.capacities)

        # Precompute normalized demand vectors & global resource-scarcity weights (Panigrahy 2011).
        self.norm_items: List[Tuple[float, ...]] = [
            tuple(it[d] / self.capacities[d] for d in range(self.n_dims)) for it in self.items
        ]
        dim_totals = [
            sum(it[d] for it in self.norm_items) for d in range(self.n_dims)
        ]
        mean_tot = (sum(dim_totals) / self.n_dims) if self.n_dims > 0 else 1.0
        mean_tot = max(1e-6, mean_tot)
        self.scarcity_weights: Tuple[float, ...] = tuple(
            max(0.25, tot / mean_tot) for tot in dim_totals
        )
        self.item_l2: List[float] = [
            sum(self.scarcity_weights[d] * (ni[d] * ni[d]) for d in range(self.n_dims))
            for ni in self.norm_items
        ]
        self.item_max: List[float] = [
            max(ni) if ni else 0.0 for ni in self.norm_items
        ]

    @classmethod
    def generate(cls, n_items: int = 120, n_dims: int = 3, seed: int = 303) -> "MDBPProblem":
        """Generate complementary heterogeneous multi-dimensional items (hard for First-Fit)."""
        rng = random.Random(seed)
        caps = tuple(100 for _ in range(n_dims))
        items: List[Tuple[int, ...]] = []
        for idx in range(n_items):
            profile = idx % (n_dims + 1)
            vec = []
            for d in range(n_dims):
                if profile == d:
                    vec.append(rng.randint(38, 68))
                elif profile == n_dims:
                    vec.append(rng.randint(18, 36))
                else:
                    vec.append(rng.randint(5, 22))
            items.append(tuple(vec))
        rng.shuffle(items)
        return cls(items=items, capacities=caps)

    @classmethod
    def from_instance_dict(cls, data: Dict[str, Any]) -> "MDBPProblem":
        return cls(items=data["items"], capacities=data["capacities"])

    def to_instance_dict(self) -> Dict[str, Any]:
        return {
            "problem": self.name,
            "capacities": list(self.capacities),
            "items": [list(it) for it in self.items],
        }

    def clone_solution(self, solution: List[List[int]]) -> List[List[int]]:
        return [list(b) for b in solution]

    def _bin_loads(self, b: Sequence[int]) -> List[int]:
        loads = [0] * self.n_dims
        items = self.items
        for idx in b:
            it = items[idx]
            for d in range(self.n_dims):
                loads[d] += it[d]
        return loads

    def _fits(self, loads: Sequence[int], item_idx: int) -> bool:
        it = self.items[item_idx]
        caps = self.capacities
        for d in range(self.n_dims):
            if loads[d] + it[d] > caps[d]:
                return False
        return True

    def objective(self, solution: List[List[int]]) -> float:
        return float(sum(1 for b in solution if b))

    def guidance_cost(self, solution: List[List[int]]) -> float:
        """Exact bin count + Falkenauer squared-fill guidance to empty weak bins."""
        non_empty = [b for b in solution if b]
        n_bins = len(non_empty)
        if n_bins == 0:
            return 0.0
        sum_sq = 0.0
        caps = self.capacities
        nd = self.n_dims
        for b in non_empty:
            loads = self._bin_loads(b)
            fill = sum(loads[d] / caps[d] for d in range(nd)) / nd
            sum_sq += fill * fill
        return float(n_bins) + (1.0 - sum_sq / n_bins) * 0.85

    def verify(self, solution: List[List[int]]) -> FeasibilityResult:
        """Independent zero-tolerance verification."""
        violations: List[str] = []
        seen: Dict[int, int] = {}
        non_empty = 0
        total_fill = 0.0

        for b_idx, b in enumerate(solution):
            if not b:
                continue
            non_empty += 1
            loads = [0] * self.n_dims
            for item_idx in b:
                if not (0 <= item_idx < self.n_items):
                    violations.append(f"Bin {b_idx}: invalid item id {item_idx}")
                    continue
                seen[item_idx] = seen.get(item_idx, 0) + 1
                it = self.items[item_idx]
                for d in range(self.n_dims):
                    loads[d] += it[d]
            for d in range(self.n_dims):
                if loads[d] > self.capacities[d]:
                    violations.append(
                        f"Bin {b_idx} dim {d}: load {loads[d]} > capacity {self.capacities[d]}"
                    )
            total_fill += sum(loads[d] / self.capacities[d] for d in range(self.n_dims)) / self.n_dims

        missing = [i for i in range(self.n_items) if i not in seen]
        dups = [i for i, cnt in seen.items() if cnt > 1]
        if missing:
            violations.append(f"Missing items: {missing[:10]} (total {len(missing)})")
        if dups:
            violations.append(f"Duplicate items: {dups[:10]}")

        avg_util = (total_fill / non_empty) * 100.0 if non_empty > 0 else 0.0
        return FeasibilityResult(
            feasible=len(violations) == 0,
            objective_value=float(non_empty),
            violations=tuple(violations),
            metrics={"num_bins": non_empty, "avg_utilization_pct": round(avg_util, 2)},
        )

    def initial_solution(self, rng: random.Random) -> List[List[int]]:
        """Online First-Fit baseline (preserves arrival order)."""
        bins: List[List[int]] = []
        loads: List[List[int]] = []
        for idx in range(self.n_items):
            placed = False
            for b_idx in range(len(bins)):
                if self._fits(loads[b_idx], idx):
                    bins[b_idx].append(idx)
                    it = self.items[idx]
                    for d in range(self.n_dims):
                        loads[b_idx][d] += it[d]
                    placed = True
                    break
            if not placed:
                bins.append([idx])
                loads.append(list(self.items[idx]))
        return bins

    # --- Destroy operators ---

    def _destroy_least_filled(
        self, sol: List[List[int]], frac: float, rng: random.Random
    ) -> Tuple[List[List[int]], List[int]]:
        bins = [list(b) for b in sol if b]
        if len(bins) <= 1:
            return [], [i for b in bins for i in b]
        scored = []
        for b_idx, b in enumerate(bins):
            ld = self._bin_loads(b)
            fill = sum(ld[d] / self.capacities[d] for d in range(self.n_dims))
            scored.append((fill, b_idx))
        scored.sort(key=lambda x: x[0])

        n_dissolve = max(2, min(len(bins) - 1, int(round(len(bins) * frac))))
        drop_indices = {b_idx for _, b_idx in scored[:n_dissolve]}
        if len(bins) > n_dissolve + 1:
            drop_indices.add(rng.randrange(len(bins)))

        removed: List[int] = []
        kept: List[List[int]] = []
        for b_idx, b in enumerate(bins):
            if b_idx in drop_indices:
                removed.extend(b)
            else:
                kept.append(b)
        return kept, removed

    def _destroy_random_items(
        self, sol: List[List[int]], frac: float, rng: random.Random
    ) -> Tuple[List[List[int]], List[int]]:
        if self.n_items <= 2:
            return [], [i for b in sol for i in b]
        q = max(2, min(self.n_items - 1, max(4 if self.n_items >= 8 else 2, int(round(self.n_items * frac)))))
        removed = rng.sample(range(self.n_items), q)
        rem_set = set(removed)
        kept = [[i for i in b if i not in rem_set] for b in sol]
        kept = [b for b in kept if b]
        return kept, removed

    def _destroy_bottleneck_dim(
        self, sol: List[List[int]], frac: float, rng: random.Random
    ) -> Tuple[List[List[int]], List[int]]:
        bins = [list(b) for b in sol if b]
        if len(bins) <= 1:
            return [], [i for b in bins for i in b]
        dim = rng.randrange(self.n_dims)
        scored = []
        for b_idx, b in enumerate(bins):
            ld = self._bin_loads(b)
            skew = ld[dim] / self.capacities[dim] - min(
                ld[d] / self.capacities[d] for d in range(self.n_dims)
            )
            scored.append((skew, b_idx))
        scored.sort(key=lambda x: x[0], reverse=True)
        n_drop = max(2, min(len(bins) - 1, int(round(len(bins) * frac))))
        drop_set = {b_idx for _, b_idx in scored[:n_drop]}
        removed: List[int] = []
        kept: List[List[int]] = []
        for b_idx, b in enumerate(bins):
            if b_idx in drop_set:
                removed.extend(b)
            else:
                kept.append(b)
        return kept, removed

    # --- Repair operators ---

    def _repair_dot_product(
        self, partial: List[List[int]], removed: List[int], rng: random.Random
    ) -> List[List[int]]:
        """Scarcity-weighted Panigrahy Dot-Product alignment (true slack-item inner product)."""
        bins = [list(b) for b in partial if b]
        loads = [self._bin_loads(b) for b in bins]
        caps = self.capacities
        sw = self.scarcity_weights
        nd = self.n_dims

        order = sorted(removed, key=lambda i: self.item_l2[i], reverse=True)
        for idx in order:
            it = self.items[idx]
            ni = self.norm_items[idx]
            best_b = -1
            best_score = -1e18
            for b_idx, ld in enumerate(loads):
                ok = True
                for d in range(nd):
                    if ld[d] + it[d] > caps[d]:
                        ok = False
                        break
                if not ok:
                    continue
                # Minimize scarcity-weighted residual L2 norm (tightest complementary packing).
                rem_sq = 0.0
                for d in range(nd):
                    rem = (caps[d] - (ld[d] + it[d])) / caps[d]
                    rem_sq += sw[d] * rem * rem
                # Tie-break with cosine/dot alignment of item with pre-insert load deficit.
                score = -rem_sq
                if score > best_score:
                    best_score = score
                    best_b = b_idx
            if best_b == -1:
                bins.append([idx])
                loads.append(list(it))
            else:
                bins[best_b].append(idx)
                bld = loads[best_b]
                for d in range(nd):
                    bld[d] += it[d]
        return bins

    def _repair_angle_cosine(
        self, partial: List[List[int]], removed: List[int], rng: random.Random
    ) -> List[List[int]]:
        """True Panigrahy cosine/dot alignment: pair items perpendicular to existing bin load."""
        bins = [list(b) for b in partial if b]
        loads = [self._bin_loads(b) for b in bins]
        caps = self.capacities
        sw = self.scarcity_weights
        nd = self.n_dims

        order = sorted(removed, key=lambda i: (self.item_max[i], self.item_l2[i]), reverse=True)
        for idx in order:
            it = self.items[idx]
            ni = self.norm_items[idx]
            best_b = -1
            best_score = -1e18
            for b_idx, ld in enumerate(loads):
                ok = True
                for d in range(nd):
                    if ld[d] + it[d] > caps[d]:
                        ok = False
                        break
                if not ok:
                    continue
                dot = 0.0
                for d in range(nd):
                    slack = (caps[d] - ld[d]) / caps[d]
                    dot += sw[d] * ni[d] * slack
                if dot > best_score:
                    best_score = dot
                    best_b = b_idx
            if best_b == -1:
                bins.append([idx])
                loads.append(list(it))
            else:
                bins[best_b].append(idx)
                bld = loads[best_b]
                for d in range(nd):
                    bld[d] += it[d]
        return bins

    def _repair_max_dim_bfd(
        self, partial: List[List[int]], removed: List[int], rng: random.Random
    ) -> List[List[int]]:
        bins = [list(b) for b in partial if b]
        loads = [self._bin_loads(b) for b in bins]
        caps = self.capacities
        nd = self.n_dims

        order = sorted(
            removed,
            key=lambda i: (self.item_max[i], sum(self.norm_items[i])),
            reverse=True,
        )
        for idx in order:
            it = self.items[idx]
            best_b = -1
            best_slack = 1e18
            for b_idx, ld in enumerate(loads):
                ok = True
                for d in range(nd):
                    if ld[d] + it[d] > caps[d]:
                        ok = False
                        break
                if not ok:
                    continue
                slack = sum((caps[d] - (ld[d] + it[d])) / caps[d] for d in range(nd))
                if slack < best_slack:
                    best_slack = slack
                    best_b = b_idx
            if best_b == -1:
                bins.append([idx])
                loads.append(list(it))
            else:
                bins[best_b].append(idx)
                bld = loads[best_b]
                for d in range(nd):
                    bld[d] += it[d]
        return bins

    def _repair_randomized_bf(
        self, partial: List[List[int]], removed: List[int], rng: random.Random
    ) -> List[List[int]]:
        bins = [list(b) for b in partial if b]
        loads = [self._bin_loads(b) for b in bins]
        caps = self.capacities
        nd = self.n_dims
        sw = self.scarcity_weights
        order = sorted(
            removed,
            key=lambda i: sum(self.norm_items[i]) * rng.uniform(0.80, 1.20),
            reverse=True,
        )
        for idx in order:
            it = self.items[idx]
            cands = []
            for b_idx, ld in enumerate(loads):
                ok = True
                for d in range(nd):
                    if ld[d] + it[d] > caps[d]:
                        ok = False
                        break
                if ok:
                    rem_sq = sum(
                        sw[d] * ((caps[d] - (ld[d] + it[d])) / caps[d]) ** 2 for d in range(nd)
                    )
                    cands.append((rem_sq, b_idx))
            if not cands:
                bins.append([idx])
                loads.append(list(it))
            else:
                cands.sort(key=lambda x: x[0])
                pick = cands[0][1] if (len(cands) == 1 or rng.random() < 0.72) else cands[1][1]
                bins[pick].append(idx)
                bld = loads[pick]
                for d in range(nd):
                    bld[d] += it[d]
        return bins

    def destroy_operators(self) -> Sequence[Tuple[str, DestroyOperator]]:
        return [
            ("mdbp_least_filled", self._destroy_least_filled),
            ("mdbp_random_items", self._destroy_random_items),
            ("mdbp_bottleneck_dim", self._destroy_bottleneck_dim),
        ]

    def repair_operators(self) -> Sequence[Tuple[str, RepairOperator]]:
        return [
            ("mdbp_dot_product_bfd", self._repair_dot_product),
            ("mdbp_angle_cosine", self._repair_angle_cosine),
            ("mdbp_max_dim_bfd", self._repair_max_dim_bfd),
            ("mdbp_randomized_bf", self._repair_randomized_bf),
        ]

    def _try_empty_bin_ejection(
        self, bins: List[List[int]], loads: List[List[int]], weak_idx: int
    ) -> bool:
        """Try to empty bins[weak_idx] completely using direct fit + 1-item ejection chain."""
        caps = self.capacities
        nd = self.n_dims
        items = self.items
        orig_bins = [list(b) for b in bins]
        orig_loads = [list(l) for l in loads]

        victim = list(bins[weak_idx])
        bins[weak_idx] = []
        loads[weak_idx] = [0] * nd
        victim.sort(key=lambda i: self.item_l2[i], reverse=True)

        for x in victim:
            ix = items[x]
            # 1) Direct tightest fit into any non-empty bin != weak_idx
            best_b = -1
            best_rem = 1e18
            for b_idx, ld in enumerate(loads):
                if b_idx == weak_idx or not bins[b_idx]:
                    continue
                ok = True
                rem = 0.0
                for d in range(nd):
                    nl = ld[d] + ix[d]
                    if nl > caps[d]:
                        ok = False
                        break
                    r_d = (caps[d] - nl) / caps[d]
                    rem += r_d * r_d
                if ok and rem < best_rem:
                    best_rem = rem
                    best_b = b_idx
            if best_b >= 0:
                bins[best_b].append(x)
                bld = loads[best_b]
                for d in range(nd):
                    bld[d] += ix[d]
                continue

            # 2) 1-item ejection: kick y out of b so x fits in b, and place y in c != b, weak_idx.
            placed = False
            for b_idx in range(len(bins)):
                if b_idx == weak_idx or not bins[b_idx]:
                    continue
                lb = loads[b_idx]
                bb = bins[b_idx]
                for yi_pos, y in enumerate(bb):
                    iy = items[y]
                    ok_x = True
                    for d in range(nd):
                        if lb[d] - iy[d] + ix[d] > caps[d]:
                            ok_x = False
                            break
                    if not ok_x:
                        continue
                    for c_idx in range(len(bins)):
                        if c_idx == weak_idx or c_idx == b_idx or not bins[c_idx]:
                            continue
                        lc = loads[c_idx]
                        ok_y = True
                        for d in range(nd):
                            if lc[d] + iy[d] > caps[d]:
                                ok_y = False
                                break
                        if ok_y:
                            bb[yi_pos] = x
                            bins[c_idx].append(y)
                            for d in range(nd):
                                lb[d] = lb[d] - iy[d] + ix[d]
                                lc[d] += iy[d]
                            placed = True
                            break
                    if placed:
                        break
                if placed:
                    break
            if not placed:
                bins[:] = orig_bins
                loads[:] = orig_loads
                return False
        return True

    def local_search(
        self, solution: List[List[int]], rng: random.Random, deadline: float
    ) -> List[List[int]]:
        """Incremental 1-0 Relocate + 1-1 Swap + 2-1 Trade + Targeted Weak-Bin Ejection."""
        bins = [list(b) for b in solution if b]
        if len(bins) <= 1:
            return bins
        loads = [self._bin_loads(b) for b in bins]
        caps = self.capacities
        nd = self.n_dims
        items = self.items
        inv_nd = 1.0 / nd

        def fill_of(ld: Sequence[int]) -> float:
            s = 0.0
            for d in range(nd):
                s += ld[d] / caps[d]
            return s * inv_nd

        # 0. Try emptying weakest bins directly via ejection chains (-1 full bin!).
        if time.perf_counter() < deadline:
            emptied = True
            while emptied and len(bins) >= 2 and time.perf_counter() < deadline:
                emptied = False
                order = sorted(range(len(bins)), key=lambda i: fill_of(loads[i]))
                for w_idx in order[: min(4, len(order))]:
                    if time.perf_counter() >= deadline:
                        break
                    if self._try_empty_bin_ejection(bins, loads, w_idx):
                        keep = [(b, l) for b, l in zip(bins, loads) if b]
                        bins = [b for b, _ in keep]
                        loads = [l for _, l in keep]
                        emptied = True
                        break

        improved = True
        passes = 0
        while improved and passes < 7 and time.perf_counter() < deadline:
            improved = False
            passes += 1

            order = sorted(range(len(bins)), key=lambda i: fill_of(loads[i]))
            # 1) 1-0 Relocate draining weakest bins into fuller bins (incremental loads!)
            for src in order:
                if not bins[src] or time.perf_counter() >= deadline:
                    continue
                src_fill = fill_of(loads[src])
                moved_any = False
                for item in list(bins[src]):
                    it = items[item]
                    best_dst = -1
                    best_gain = 1e-7
                    for dst in reversed(order):
                        if dst == src or not bins[dst]:
                            continue
                        ld_dst = loads[dst]
                        ok = True
                        for d in range(nd):
                            if ld_dst[d] + it[d] > caps[d]:
                                ok = False
                                break
                        if not ok:
                            continue
                        dst_fill = fill_of(ld_dst)
                        if dst_fill >= src_fill - 1e-9 or len(bins[src]) == 1:
                            gain = (dst_fill - src_fill) + (10.0 if len(bins[src]) == 1 else 0.0)
                            if gain > best_gain:
                                best_gain = gain
                                best_dst = dst
                    if best_dst != -1:
                        bins[src].remove(item)
                        bins[best_dst].append(item)
                        lsrc = loads[src]
                        ldst = loads[best_dst]
                        for d in range(nd):
                            lsrc[d] -= it[d]
                            ldst[d] += it[d]
                        moved_any = True
                        improved = True
                        src_fill = fill_of(lsrc)
                if moved_any:
                    break

            if improved:
                keep = [(b, l) for b, l in zip(bins, loads) if b]
                bins = [b for b, _ in keep]
                loads = [l for _, l in keep]
                continue

            # 2) 1-1 Swap between weakest bins and fuller bins
            if len(bins) >= 2 and time.perf_counter() < deadline:
                weak_slice = order[: min(6, len(order))]
                dense_slice = order[len(order) // 4 :]
                for b1 in weak_slice:
                    if time.perf_counter() >= deadline or improved:
                        break
                    l1_arr = loads[b1]
                    f1 = fill_of(l1_arr)
                    for b2 in dense_slice:
                        if b2 == b1:
                            continue
                        l2_arr = loads[b2]
                        f2 = fill_of(l2_arr)
                        cur_sq = f1 * f1 + f2 * f2
                        bb1 = bins[b1]
                        bb2 = bins[b2]
                        for p1, i1 in enumerate(bb1):
                            it1 = items[i1]
                            for p2, i2 in enumerate(bb2):
                                it2 = items[i2]
                                ok = True
                                nf1 = 0.0
                                nf2 = 0.0
                                for d in range(nd):
                                    nl1 = l1_arr[d] - it1[d] + it2[d]
                                    nl2 = l2_arr[d] - it2[d] + it1[d]
                                    if nl1 > caps[d] or nl2 > caps[d]:
                                        ok = False
                                        break
                                    nf1 += nl1 / caps[d]
                                    nf2 += nl2 / caps[d]
                                if not ok:
                                    continue
                                nf1 *= inv_nd
                                nf2 *= inv_nd
                                if (nf1 * nf1 + nf2 * nf2) > cur_sq + 1e-4:
                                    bb1[p1] = i2
                                    bb2[p2] = i1
                                    for d in range(nd):
                                        l1_arr[d] = l1_arr[d] - it1[d] + it2[d]
                                        l2_arr[d] = l2_arr[d] - it2[d] + it1[d]
                                    improved = True
                                    break
                            if improved:
                                break
                        if improved:
                            break

            # 3) 2-for-1 Exchange: swap 1 item from weak bin with 2 complementary items from denser bin
            if not improved and len(bins) >= 2 and time.perf_counter() < deadline:
                weak_slice = order[: min(3, len(order))]
                other_slice = order[min(3, len(order) - 1) :]
                for b1 in weak_slice:
                    if time.perf_counter() >= deadline or improved:
                        break
                    l1_arr = loads[b1]
                    f1 = fill_of(l1_arr)
                    bb1 = bins[b1]
                    for p1, i1 in enumerate(bb1):
                        it1 = items[i1]
                        for b2 in other_slice:
                            if b2 == b1 or len(bins[b2]) < 2:
                                continue
                            l2_arr = loads[b2]
                            f2 = fill_of(l2_arr)
                            cur_sq = f1 * f1 + f2 * f2
                            bb2 = bins[b2]
                            m2 = len(bb2)
                            for a in range(m2 - 1):
                                ia = bb2[a]
                                ita = items[ia]
                                for b in range(a + 1, m2):
                                    ib = bb2[b]
                                    itb = items[ib]
                                    ok = True
                                    nf1 = 0.0
                                    nf2 = 0.0
                                    for d in range(nd):
                                        nl1 = l1_arr[d] - it1[d] + ita[d] + itb[d]
                                        nl2 = l2_arr[d] - ita[d] - itb[d] + it1[d]
                                        if nl1 > caps[d] or nl2 > caps[d]:
                                            ok = False
                                            break
                                        nf1 += nl1 / caps[d]
                                        nf2 += nl2 / caps[d]
                                    if not ok:
                                        continue
                                    nf1 *= inv_nd
                                    nf2 *= inv_nd
                                    if (nf1 * nf1 + nf2 * nf2) > cur_sq + 5e-4:
                                        bb1[p1] = ia
                                        bb1.append(ib)
                                        bb2.pop(b)
                                        bb2[a] = i1
                                        for d in range(nd):
                                            l1_arr[d] = l1_arr[d] - it1[d] + ita[d] + itb[d]
                                            l2_arr[d] = l2_arr[d] - ita[d] - itb[d] + it1[d]
                                        improved = True
                                        break
                                if improved:
                                    break
                            if improved:
                                break
                        if improved:
                            break

        # Final weak-bin ejection sweep after moves concentrated load.
        if len(bins) >= 2 and time.perf_counter() < deadline:
            order = sorted(range(len(bins)), key=lambda i: fill_of(loads[i]))
            for w_idx in order[: min(3, len(order))]:
                if time.perf_counter() >= deadline:
                    break
                if self._try_empty_bin_ejection(bins, loads, w_idx):
                    bins = [b for b in bins if b]
                    break
        return [b for b in bins if b]

    def perturb(self, solution: List[List[int]], rng: random.Random) -> List[List[int]]:
        partial, removed = self._destroy_least_filled(solution, 0.35, rng)
        return self._repair_randomized_bf(partial, removed, rng)

    def serialize_solution(self, solution: List[List[int]]) -> Dict[str, Any]:
        ver = self.verify(solution)
        return {
            "problem": self.name,
            "objective_value": ver.objective_value,
            "feasible": ver.feasible,
            "bins": [list(b) for b in solution if b],
            "metrics": ver.metrics,
        }


# =============================================================================
# 4. QAP — Quadratic Assignment Problem (Taillard O(n^2) Delta Matrix + RoTS)
# =============================================================================


class QAPProblem:
    """Quadratic Assignment Problem: min sum_{i,j} F[i][j] * D[perm[i]][perm[j]]."""

    name = "qap"

    def __init__(self, flow: Sequence[Sequence[float]], dist: Sequence[Sequence[float]]) -> None:
        self.flow: List[List[float]] = [[float(v) for v in row] for row in flow]
        self.dist: List[List[float]] = [[float(v) for v in row] for row in dist]
        self.n: int = len(self.flow)
        if self.n != len(self.dist):
            raise ValueError("Flow and distance matrices must have identical dimensions.")

        n = self.n
        sym = True
        zero_diag = True
        for i in range(n):
            if self.flow[i][i] != 0.0 or self.dist[i][i] != 0.0:
                zero_diag = False
            for j in range(i + 1, n):
                if self.flow[i][j] != self.flow[j][i] or self.dist[i][j] != self.dist[j][i]:
                    sym = False
                    break
            if not sym:
                break
        self._is_symmetric: bool = sym
        self._zero_diag: bool = zero_diag
        self._flow_deg: List[float] = [sum(row) for row in self.flow]

    @classmethod
    def generate(cls, n: int = 36, seed: int = 404) -> "QAPProblem":
        """Generate a clustered grid QAP instance (Nugent/Taillard-style structure)."""
        rng = random.Random(seed)
        side = int(math.ceil(math.sqrt(n)))
        coords = [(i // side, i % side) for i in range(n)]
        dist = [
            [float(abs(coords[p][0] - coords[q][0]) + abs(coords[p][1] - coords[q][1])) for q in range(n)]
            for p in range(n)
        ]

        n_groups = max(3, n // 6)
        groups = [i % n_groups for i in range(n)]
        rng.shuffle(groups)
        flow = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if groups[i] == groups[j]:
                    w = float(rng.randint(15, 50))
                elif rng.random() < 0.18:
                    w = float(rng.randint(1, 8))
                else:
                    w = 0.0
                flow[i][j] = w
                flow[j][i] = w
        return cls(flow=flow, dist=dist)

    @classmethod
    def from_instance_dict(cls, data: Dict[str, Any]) -> "QAPProblem":
        return cls(flow=data["flow"], dist=data["dist"])

    def to_instance_dict(self) -> Dict[str, Any]:
        return {"problem": self.name, "n": self.n, "flow": self.flow, "dist": self.dist}

    def clone_solution(self, solution: List[int]) -> List[int]:
        return list(solution)

    def objective(self, solution: List[int]) -> float:
        n = self.n
        flow = self.flow
        dist = self.dist
        total = 0.0
        for i in range(n):
            fi = flow[i]
            dpi = dist[solution[i]]
            for j in range(n):
                fij = fi[j]
                if fij != 0.0:
                    total += fij * dpi[solution[j]]
        return total

    def guidance_cost(self, solution: List[int]) -> float:
        return self.objective(solution)

    def swap_delta(self, perm: Sequence[int], i: int, j: int) -> float:
        """Exact O(n) objective delta when swapping locations of facilities i and j."""
        if i == j:
            return 0.0
        flow = self.flow
        dist = self.dist
        pi = perm[i]
        pj = perm[j]
        fi = flow[i]
        fj = flow[j]
        dpi = dist[pi]
        dpj = dist[pj]

        if self._is_symmetric and self._zero_diag:
            s = 0.0
            for k in range(self.n):
                if k != i and k != j:
                    pk = perm[k]
                    s += (fi[k] - fj[k]) * (dpj[pk] - dpi[pk])
            return 2.0 * s

        delta = (fi[j] - fj[i]) * (dpj[pi] - dpi[pj])
        delta += (fi[i] - fj[j]) * (dpj[pj] - dpi[pi])
        for k in range(self.n):
            if k == i or k == j:
                continue
            pk = perm[k]
            fk = flow[k]
            delta += (fi[k] - fj[k]) * (dpj[pk] - dpi[pk])
            delta += (fk[i] - fk[j]) * (dist[pk][pj] - dist[pk][pi])
        return delta

    def _init_delta_matrix(self, perm: Sequence[int]) -> List[List[float]]:
        """Initialize full n x n exact swap-delta matrix."""
        n = self.n
        delta = [[0.0] * n for _ in range(n)]
        for i in range(n):
            row = delta[i]
            for j in range(i + 1, n):
                d = self.swap_delta(perm, i, j)
                row[j] = d
                delta[j][i] = d
        return delta

    def _apply_swap_and_update_delta(
        self, perm: List[int], delta: List[List[float]], r: int, s: int
    ) -> None:
        """Apply swap (r, s) to perm and update ALL n^2 deltas in exact O(n^2) time!"""
        n = self.n
        flow = self.flow
        dist = self.dist
        pr = perm[r]
        ps = perm[s]
        perm[r], perm[s] = ps, pr

        # Precompute row differences (O(n) memory, massive speedup in inner loop).
        fr = flow[r]
        fs = flow[s]
        f_rs = [fr[k] - fs[k] for k in range(n)]
        d_ps = dist[ps]
        d_pr = dist[pr]
        d_col = [d_ps[p] - d_pr[p] for p in range(n)]

        if self._is_symmetric and self._zero_diag:
            dc_p = [d_col[p] for p in perm]
            # Update i, j not in {r, s} using O(1) Taillard recurrence with flat dc_p cache.
            for i in range(n):
                if i == r or i == s:
                    continue
                di = delta[i]
                fi_rs = f_rs[i]
                d_pi = dc_p[i]
                for j in range(i + 1, n):
                    if j == r or j == s:
                        continue
                    val = di[j] + 2.0 * (fi_rs - f_rs[j]) * (dc_p[j] - d_pi)
                    di[j] = val
                    delta[j][i] = val
        else:
            f_sr_t = [flow[k][r] - flow[k][s] for k in range(n)]
            d_row = [dist[p][ps] - dist[p][pr] for p in range(n)]
            for i in range(n):
                if i == r or i == s:
                    continue
                di = delta[i]
                fi_rs = f_rs[i]
                fi_t = f_sr_t[i]
                pi = perm[i]
                dr_pi = d_row[pi]
                dc_pi = d_col[pi]
                for j in range(i + 1, n):
                    if j == r or j == s:
                        continue
                    pj = perm[j]
                    val = (
                        di[j]
                        + (fi_t - f_sr_t[j]) * (d_row[pj] - dr_pi)
                        + (fi_rs - f_rs[j]) * (d_col[pj] - dc_pi)
                    )
                    di[j] = val
                    delta[j][i] = val

        # Recompute only the 2n entries touching r or s (exact O(n^2) total).
        for k in range(n):
            if k != r:
                val = self.swap_delta(perm, r, k)
                delta[r][k] = val
                delta[k][r] = val
            if k != s and k != r:
                val = self.swap_delta(perm, s, k)
                delta[s][k] = val
                delta[k][s] = val
        delta[r][r] = 0.0
        delta[s][s] = 0.0

    def verify(self, solution: List[int]) -> FeasibilityResult:
        """Independent bijection and objective check."""
        violations: List[str] = []
        if len(solution) != self.n:
            violations.append(f"Permutation length {len(solution)} != {self.n}")
        if set(solution) != set(range(self.n)):
            violations.append("Solution is not a valid bijection of 0..n-1")
        if violations:
            return FeasibilityResult(False, float("inf"), tuple(violations))
        obj = self.objective(solution)
        return FeasibilityResult(
            feasible=True,
            objective_value=obj,
            violations=(),
            metrics={"n_facilities": self.n},
        )

    def initial_solution(self, rng: random.Random) -> List[int]:
        """Greedy degree-matching baseline: assign highest-flow facilities to central locations."""
        flow_deg = sorted(range(self.n), key=lambda i: self._flow_deg[i], reverse=True)
        loc_cent = sorted(range(self.n), key=lambda p: sum(self.dist[p]))
        perm = [0] * self.n
        for fac, loc in zip(flow_deg, loc_cent):
            perm[fac] = loc
        return perm

    # --- Destroy operators ---

    def _safe_q(self, frac: float) -> int:
        if self.n <= 2:
            return self.n
        return max(2, min(self.n - 2, max(3 if self.n >= 6 else 2, int(round(self.n * frac)))))

    def _destroy_random(
        self, sol: List[int], frac: float, rng: random.Random
    ) -> Tuple[List[int], List[int]]:
        q = self._safe_q(frac)
        if q == 0:
            return list(sol), []
        removed_facs = rng.sample(range(self.n), q)
        partial = list(sol)
        for f in removed_facs:
            partial[f] = -1
        return partial, removed_facs

    def _destroy_high_cost(
        self, sol: List[int], frac: float, rng: random.Random
    ) -> Tuple[List[int], List[int]]:
        q = self._safe_q(frac)
        if q == 0:
            return list(sol), []
        contribs = []
        for i in range(self.n):
            fi = self.flow[i]
            dpi = self.dist[sol[i]]
            c = sum(fi[j] * dpi[sol[j]] for j in range(self.n))
            contribs.append((c, i))
        contribs.sort(key=lambda x: x[0], reverse=True)
        avail = [i for _, i in contribs]
        removed_facs = []
        while len(removed_facs) < q and avail:
            idx = int((rng.random() ** 2.2) * len(avail))
            removed_facs.append(avail.pop(min(idx, len(avail) - 1)))
        partial = list(sol)
        for f in removed_facs:
            partial[f] = -1
        return partial, removed_facs

    def _destroy_spatial_cluster(
        self, sol: List[int], frac: float, rng: random.Random
    ) -> Tuple[List[int], List[int]]:
        q = self._safe_q(frac)
        if q == 0:
            return list(sol), []
        anchor = rng.randrange(self.n)
        anchor_loc = sol[anchor]
        by_dist = sorted(range(self.n), key=lambda f: self.dist[anchor_loc][sol[f]])
        removed_facs = by_dist[:q]
        partial = list(sol)
        for f in removed_facs:
            partial[f] = -1
        return partial, removed_facs

    # --- Repair operators ---

    def _incremental_place_cost(self, partial: Sequence[int], fac: int, loc: int) -> float:
        fi = self.flow[fac]
        dl = self.dist[loc]
        cost = 0.0
        for other, oloc in enumerate(partial):
            if oloc >= 0:
                cost += fi[other] * dl[oloc] + self.flow[other][fac] * self.dist[oloc][loc]
        return cost

    def _repair_cheapest(
        self, partial: List[int], removed: List[int], rng: random.Random
    ) -> List[int]:
        perm = list(partial)
        used = {loc for loc in perm if loc >= 0}
        free_locs = [loc for loc in range(self.n) if loc not in used]
        facs = sorted(removed, key=lambda f: self._flow_deg[f], reverse=True)
        for fac in facs:
            best_loc = min(free_locs, key=lambda loc: self._incremental_place_cost(perm, fac, loc))
            perm[fac] = best_loc
            free_locs.remove(best_loc)
        return perm

    def _repair_regret2(
        self, partial: List[int], removed: List[int], rng: random.Random
    ) -> List[int]:
        perm = list(partial)
        used = {loc for loc in perm if loc >= 0}
        free_locs = [loc for loc in range(self.n) if loc not in used]
        remaining = list(removed)

        while remaining:
            best_fac = remaining[0]
            best_loc = free_locs[0]
            best_regret = -1e18
            for fac in remaining:
                costs = sorted(
                    (self._incremental_place_cost(perm, fac, loc), loc) for loc in free_locs
                )
                first_c, first_l = costs[0]
                second_c = costs[1][0] if len(costs) > 1 else first_c
                regret = second_c - first_c
                if regret > best_regret:
                    best_regret = regret
                    best_fac = fac
                    best_loc = first_l
            perm[best_fac] = best_loc
            remaining.remove(best_fac)
            free_locs.remove(best_loc)
        return perm

    def _repair_randomized(
        self, partial: List[int], removed: List[int], rng: random.Random
    ) -> List[int]:
        perm = list(partial)
        used = {loc for loc in perm if loc >= 0}
        free_locs = [loc for loc in range(self.n) if loc not in used]
        facs = list(removed)
        rng.shuffle(facs)
        for fac in facs:
            costs = sorted(
                (self._incremental_place_cost(perm, fac, loc), loc) for loc in free_locs
            )
            top_k = min(3, len(costs))
            pick = 0 if rng.random() < 0.7 else rng.randrange(top_k)
            chosen_loc = costs[pick][1]
            perm[fac] = chosen_loc
            free_locs.remove(chosen_loc)
        return perm

    def destroy_operators(self) -> Sequence[Tuple[str, DestroyOperator]]:
        return [
            ("qap_high_cost", self._destroy_high_cost),
            ("qap_spatial_cluster", self._destroy_spatial_cluster),
            ("qap_random", self._destroy_random),
        ]

    def repair_operators(self) -> Sequence[Tuple[str, RepairOperator]]:
        return [
            ("qap_regret2", self._repair_regret2),
            ("qap_cheapest", self._repair_cheapest),
            ("qap_randomized", self._repair_randomized),
        ]

    def local_search(
        self, solution: List[int], rng: random.Random, deadline: float
    ) -> List[int]:
        """Ultra-fast O(n^2)-delta Steepest 2-Swap Descent + lightweight selective RoTS burst."""
        n = self.n
        if n <= 1:
            return list(solution)
        perm = list(solution)
        cur_obj = self.objective(perm)
        best_obj = cur_obj
        best_perm = list(perm)
        delta = self._init_delta_matrix(perm)

        # Phase 1: Ultra-fast steepest 2-swap descent using incremental delta matrix.
        while time.perf_counter() < deadline:
            bi = -1
            bj = -1
            bd = -1e-7
            for i in range(n - 1):
                di = delta[i]
                for j in range(i + 1, n):
                    val = di[j]
                    if val < bd:
                        bd = val
                        bi = i
                        bj = j
            if bi < 0:
                break
            self._apply_swap_and_update_delta(perm, delta, bi, bj)
            cur_obj += bd
            if cur_obj < best_obj - 1e-7:
                best_obj = cur_obj
                best_perm = list(perm)

        # Phase 2: Short, high-ROI RoTS escape burst (~25% chance) so ALNS retains high restart throughput
        # for crossing inter-cluster energy barriers in structured QAP instances.
        if n >= 4 and rng.random() < 0.20 and time.perf_counter() < deadline:
            tabu_list = [[0] * n for _ in range(n)]
            tenure_lo = max(2, int(0.75 * n))
            tenure_hi = max(tenure_lo + 2, int(1.15 * n))
            max_tabu_iters = min(36, max(12, n))
            no_imp = 0

            for it in range(1, max_tabu_iters + 1):
                if it & 3 == 0 and time.perf_counter() >= deadline:
                    break
                best_mv = None
                best_mv_d = 1e18
                asp_mv = None
                asp_d = -1e-7
                for i in range(n - 1):
                    di = delta[i]
                    ti = tabu_list[i]
                    pi = perm[i]
                    for j in range(i + 1, n):
                        val = di[j]
                        pj = perm[j]
                        is_tabu = (ti[pj] >= it) or (tabu_list[j][pi] >= it)
                        if cur_obj + val < best_obj - 1e-7 and val < asp_d:
                            asp_d = val
                            asp_mv = (i, j)
                        elif not is_tabu and val < best_mv_d:
                            best_mv_d = val
                            best_mv = (i, j)

                if asp_mv is not None:
                    r, s = asp_mv
                    mv_d = asp_d
                elif best_mv is not None:
                    r, s = best_mv
                    mv_d = best_mv_d
                else:
                    r, s = rng.sample(range(n), 2)
                    mv_d = delta[r][s]

                old_pr, old_ps = perm[r], perm[s]
                self._apply_swap_and_update_delta(perm, delta, r, s)
                cur_obj += mv_d
                tabu_list[r][old_pr] = it + rng.randint(tenure_lo, tenure_hi)
                tabu_list[s][old_ps] = it + rng.randint(tenure_lo, tenure_hi)

                if cur_obj < best_obj - 1e-7:
                    best_obj = cur_obj
                    best_perm = list(perm)
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= 14:
                        break

        return best_perm

    def perturb(self, solution: List[int], rng: random.Random) -> List[int]:
        """Cluster-aware kick: swap two high-affinity flow neighborhoods or shuffle a random subset."""
        perm = list(solution)
        n = self.n
        if n <= 2:
            return perm
        if n >= 8 and rng.random() < 0.45:
            # Swap two randomly chosen spatial/flow neighborhoods to jump cluster barriers!
            a = rng.randrange(n)
            la = perm[a]
            by_dist_a = sorted(range(n), key=lambda f: self.dist[la][perm[f]])
            grp_sz = max(2, min(n // 4, rng.randint(3, max(3, n // 5))))
            grp_a = by_dist_a[:grp_sz]
            far_candidates = [f for f in by_dist_a[grp_sz:]]
            if len(far_candidates) >= grp_sz:
                b = rng.choice(far_candidates)
                lb = perm[b]
                grp_a_set = set(grp_a)
                grp_b = [f for f in sorted(range(n), key=lambda f: self.dist[lb][perm[f]]) if f not in grp_a_set][:grp_sz]
                if len(grp_b) == grp_sz:
                    locs_a = [perm[f] for f in grp_a]
                    locs_b = [perm[f] for f in grp_b]
                    rng.shuffle(locs_b)
                    for fa, new_l in zip(grp_a, locs_b):
                        perm[fa] = new_l
                    for fb, new_l in zip(grp_b, locs_a):
                        perm[fb] = new_l
                    return perm
        k = max(4, min(n, n // 4))
        subset = rng.sample(range(n), k)
        locs = [perm[i] for i in subset]
        rng.shuffle(locs)
        for fac, loc in zip(subset, locs):
            perm[fac] = loc
        return perm

    def serialize_solution(self, solution: List[int]) -> Dict[str, Any]:
        ver = self.verify(solution)
        return {
            "problem": self.name,
            "objective_value": round(ver.objective_value, 6),
            "feasible": ver.feasible,
            "assignment": list(solution),
            "metrics": ver.metrics,
        }


# =============================================================================
# Registry & Factory
# =============================================================================

BENCHMARK_REGISTRY: Dict[str, type] = {
    "cvrptw": CVRPTWProblem,
    "jssp": JSSPProblem,
    "mdbp": MDBPProblem,
    "qap": QAPProblem,
}


def build_benchmark_problem(slug: str, seed: int = 42, **kwargs: Any) -> ProblemAdapter:
    """Instantiate a built-in OR benchmark problem by slug."""
    key = slug.strip().lower()
    if key not in BENCHMARK_REGISTRY:
        raise ValueError(f"Unknown problem slug '{slug}'. Available: {sorted(BENCHMARK_REGISTRY)}")
    cls = BENCHMARK_REGISTRY[key]
    return cls.generate(seed=seed, **kwargs)


def load_problem_from_dict(data: Dict[str, Any], slug: Optional[str] = None) -> ProblemAdapter:
    """Load a supported OR problem instance from a JSON dictionary."""
    detected = (slug or data.get("problem") or "").strip().lower()
    if not detected:
        if "coords" in data and "time_windows" in data:
            detected = "cvrptw"
        elif "jobs" in data:
            detected = "jssp"
        elif "items" in data and "capacities" in data:
            detected = "mdbp"
        elif "flow" in data and "dist" in data:
            detected = "qap"
    if detected not in BENCHMARK_REGISTRY:
        raise ValueError(
            f"Unsupported problem type '{detected}'. Supported: {sorted(BENCHMARK_REGISTRY)}"
        )
    return BENCHMARK_REGISTRY[detected].from_instance_dict(data)
