"""Small reproducible benchmark for the L2R TSP/CVRP integrations.

This is a sanity-scale experiment (20 TSP seeds at n=10/20 and 10 CVRP seeds),
not a research performance study. TSP reference values are exact (Held-Karp
for small n, a DFJ cutting-plane MILP for n=20). CVRP reference values come
from a simple nearest-neighbour + 2-opt baseline, not an exact solver.

Run from the PyEPO root:
    .venv\\Scripts\\python.exe experiments\\benchmark_l2r.py
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from pyepo.model import vrpModel
from pyepo.model.l2r import L2RModel
from pyepo.model.l2r.pipeline import solve_cvrp_from_model

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"


def pairwise(coords: np.ndarray) -> np.ndarray:
    coords = np.asarray(coords, dtype=float)
    delta = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(delta * delta, axis=2))
    np.fill_diagonal(dist, 0.0)
    return dist


def upper_cost(coords: np.ndarray) -> np.ndarray:
    n = len(coords)
    dist = pairwise(coords)
    return dist[np.triu_indices(n, k=1)]


def tour_cost(tour, dist) -> float:
    n = len(tour)
    return float(sum(dist[tour[i], tour[(i + 1) % n]] for i in range(n)))


# ---------- exact TSP references ----------

def held_karp(coords: np.ndarray):
    """Exact TSP via O(n^2 2^n) DP, for small n."""
    n = len(coords)
    dist = pairwise(coords)
    m = n - 1
    size = 1 << m
    dp = np.full((size, m), np.inf)
    parent = np.full((size, m), -1, dtype=np.int64)
    for j in range(m):
        dp[1 << j, j] = dist[0, j + 1]
    customer_dist = dist[1:, 1:]
    for mask in range(1, size):
        if mask & (mask - 1) == 0:
            continue
        for j in range(m):
            if not (mask & (1 << j)):
                continue
            prev = mask ^ (1 << j)
            vals = dp[prev] + customer_dist[:, j]
            k = int(np.argmin(vals))
            if vals[k] < dp[mask, j]:
                dp[mask, j] = vals[k]
                parent[mask, j] = k
    full = size - 1
    last = int(np.argmin(dp[full] + dist[1:, 0]))
    best = float(dp[full, last] + dist[last + 1, 0])
    rev = []
    mask, j = full, last
    while j != -1:
        rev.append(j + 1)
        pj = int(parent[mask, j])
        mask ^= 1 << j
        j = pj
    tour = [0] + rev[::-1]
    return best, tour


def exact_tsp_milp(coords: np.ndarray, time_limit: float = 60.0):
    """Exact symmetric TSP via iterative DFJ subtour-elimination MILPs."""
    n = len(coords)
    dist = pairwise(coords)
    ii, jj = np.triu_indices(n, k=1)
    edges = list(zip(ii.tolist(), jj.tolist()))
    m = len(edges)
    c = dist[ii, jj].astype(float)

    rows, cols, vals, lb, ub = [], [], [], [], []
    # Every node has degree two.
    for node in range(n):
        r = len(lb)
        for e, (a, b) in enumerate(edges):
            if a == node or b == node:
                rows.append(r)
                cols.append(e)
                vals.append(1.0)
        lb.append(2.0)
        ub.append(2.0)

    for iteration in range(1, 100):
        A = coo_matrix(
            (vals, (rows, cols)), shape=(len(lb), m)
        ).tocsr()
        res = milp(
            c=c,
            integrality=np.ones(m),
            bounds=Bounds(np.zeros(m), np.ones(m)),
            constraints=LinearConstraint(A, np.asarray(lb), np.asarray(ub)),
            options={
                "time_limit": time_limit,
                "mip_rel_gap": 0.0,
                "disp": False,
            },
        )
        if res.status != 0:
            raise RuntimeError(
                f"exact TSP MILP did not prove optimality: "
                f"status={res.status}, {res.message}"
            )
        x = np.rint(np.asarray(res.x, dtype=float)).astype(int)
        adj = [[] for _ in range(n)]
        for e, (a, b) in enumerate(edges):
            if x[e]:
                adj[a].append(b)
                adj[b].append(a)
        if any(len(a) != 2 for a in adj):
            raise RuntimeError("MILP solution is not a 2-factor")

        seen = set()
        components = []
        for start in range(n):
            if start in seen:
                continue
            stack = [start]
            seen.add(start)
            component = []
            while stack:
                u = stack.pop()
                component.append(u)
                for v in adj[u]:
                    if v not in seen:
                        seen.add(v)
                        stack.append(v)
            components.append(component)

        if len(components) == 1:
            tour = [0]
            prev, cur = -1, 0
            for _ in range(n - 1):
                nxt = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
                tour.append(nxt)
                prev, cur = cur, nxt
            objective = tour_cost(tour, dist)
            if abs(objective - res.fun) > 1e-5:
                raise RuntimeError("tour objective does not match MILP objective")
            return float(objective), tour

        for component in components:
            if len(component) == n:
                continue
            inside = set(component)
            r = len(lb)
            for e, (a, b) in enumerate(edges):
                if a in inside and b in inside:
                    rows.append(r)
                    cols.append(e)
                    vals.append(1.0)
            lb.append(-np.inf)
            ub.append(len(component) - 1)

    raise RuntimeError("DFJ cutting-plane loop hit the iteration cap")


def exact_tsp(coords: np.ndarray):
    if len(coords) <= 12:
        return held_karp(coords)
    return exact_tsp_milp(coords)


# ---------- simple TSP baselines ----------

def nearest_neighbor(coords: np.ndarray):
    n = len(coords)
    dist = pairwise(coords)
    unvisited = set(range(1, n))
    tour = [0]
    current = 0
    while unvisited:
        nxt = min(unvisited, key=lambda j: dist[current, j])
        tour.append(nxt)
        unvisited.remove(nxt)
        current = nxt
    return tour


def two_opt_tour(tour, dist):
    best = list(tour)
    n = len(best)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for k in range(i + 1, n):
                a, b = best[i - 1], best[i]
                c, d = best[k], best[(k + 1) % n]
                delta = dist[a, c] + dist[b, d] - dist[a, b] - dist[c, d]
                if delta < -1e-12:
                    best[i:k + 1] = reversed(best[i:k + 1])
                    improved = True
                    break
            if improved:
                break
    return best


# ---------- CVRP baseline ----------

def cvrp_nearest_neighbor(coords, demands, capacity):
    n = len(coords)
    dist = pairwise(coords)
    unvisited = set(range(1, n))
    routes = []
    while unvisited:
        route = [0]
        load = 0.0
        current = 0
        while True:
            candidates = [
                j for j in unvisited
                if demands[j - 1] <= capacity - load + 1e-9
            ]
            if not candidates:
                break
            nxt = min(candidates, key=lambda j: (dist[current, j], j))
            route.append(nxt)
            unvisited.remove(nxt)
            load += float(demands[nxt - 1])
            current = nxt
        route.append(0)
        # intra-route 2-opt, with depot fixed at both ends
        improved = True
        while improved:
            improved = False
            m = len(route)
            for i in range(1, m - 2):
                for k in range(i + 1, m - 1):
                    a, b = route[i - 1], route[i]
                    c, d = route[k], route[(k + 1) % m]
                    delta = dist[a, c] + dist[b, d] - dist[a, b] - dist[c, d]
                    if delta < -1e-12:
                        route[i:k + 1] = reversed(route[i:k + 1])
                        improved = True
                        break
                if improved:
                    break
        routes.append(route)
    return routes


def cvrp_cost(routes, dist):
    total = 0.0
    for route in routes:
        for a, b in zip(route, route[1:]):
            total += float(dist[a, b])
    return total


# ---------- main benchmark ----------

def summarize(values):
    return {
        "mean": float(statistics.mean(values)),
        "std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "median": float(statistics.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def run_tsp(args):
    print("=" * 78)
    print(f"TSP benchmark: n={args.tsp_sizes}, seeds=0..{args.tsp_seeds - 1}")
    print("=" * 78)
    records = []
    for n in args.tsp_sizes:
        model = L2RModel(n)
        print(f"\n--- TSP n={n} ---")
        for seed in range(args.tsp_seeds):
            rng = np.random.default_rng(seed)
            coords = rng.uniform(0.0, 1.0, size=(n, 2))
            q = upper_cost(coords)

            t0 = time.perf_counter()
            model.setObj(q)
            x, objective = model.solve()
            l2r_time = time.perf_counter() - t0
            if abs(float(q @ x) - objective) > 1e-9:
                raise RuntimeError("L2R objective is not q @ x")

            t0 = time.perf_counter()
            opt_obj, opt_tour = exact_tsp(coords)
            exact_time = time.perf_counter() - t0

            t0 = time.perf_counter()
            nn_tour = nearest_neighbor(coords)
            nn_obj = tour_cost(nn_tour, pairwise(coords))
            two_tour = two_opt_tour(nn_tour, pairwise(coords))
            two_obj = tour_cost(two_tour, pairwise(coords))
            baseline_time = time.perf_counter() - t0

            rec = {
                "seed": seed,
                "n": n,
                "l2r_obj": float(objective),
                "exact_obj": float(opt_obj),
                "l2r_gap_pct": (float(objective) - float(opt_obj)) / float(opt_obj) * 100.0,
                "nn_obj": float(nn_obj),
                "nn_gap_pct": (float(nn_obj) - float(opt_obj)) / float(opt_obj) * 100.0,
                "two_opt_obj": float(two_obj),
                "two_opt_gap_pct": (float(two_obj) - float(opt_obj)) / float(opt_obj) * 100.0,
                "l2r_seconds": l2r_time,
                "exact_seconds": exact_time,
                "baseline_seconds": baseline_time,
                "mds_kind": model.last_mds_kind,
                "stress_skipped": bool(model.last_stress_skipped),
                "initial_stress": float(model.last_initial_stress),
                "final_stress": float(model.last_final_stress),
                "l2r_optimal": bool(abs(float(objective) - float(opt_obj)) < 1e-9),
                "l2r_tour": json.dumps(list(model.last_tour)),
                "exact_tour": json.dumps(list(opt_tour)),
            }
            records.append(rec)
            print(
                f"seed={seed:02d}  L2R={objective:.6f}  exact={opt_obj:.6f}  "
                f"gap={rec['l2r_gap_pct']:+.2f}%  "
                f"2opt_gap={rec['two_opt_gap_pct']:+.2f}%  "
                f"time={l2r_time:.3f}s"
            )

        subset = [r for r in records if r["n"] == n]
        print(
            f"Summary n={n}, {len(subset)} seeds: "
            f"L2R mean gap={statistics.mean(r['l2r_gap_pct'] for r in subset):+.2f}% "
            f"(median {statistics.median(r['l2r_gap_pct'] for r in subset):+.2f}%), "
            f"L2R exact hits={sum(r['l2r_optimal'] for r in subset)}/{len(subset)}, "
            f"L2R mean time={statistics.mean(r['l2r_seconds'] for r in subset):.3f}s, "
            f"2opt mean gap={statistics.mean(r['two_opt_gap_pct'] for r in subset):+.2f}%"
        )
    return records


def run_cvrp(args):
    print("\n" + "=" * 78)
    print(
        f"CVRP benchmark: 20 nodes (19 customers + depot), "
        f"seeds=0..{args.cvrp_seeds - 1}, capacity=50, num_vehicle=10"
    )
    print("=" * 78)
    records = []
    num_nodes = 20
    capacity = 50
    num_vehicle = 10
    for seed in range(args.cvrp_seeds):
        rng = np.random.default_rng(seed)
        coords = rng.uniform(0.0, 1.0, size=(num_nodes, 2))
        demands = rng.integers(1, 10, size=num_nodes - 1).astype(float)
        dist = pairwise(coords)
        q = dist[np.triu_indices(num_nodes, k=1)]
        # Rebuild so demands live in a fresh model; model loading is cached by
        # the inference module. The per-instance time below measures only
        # setObj + solve (including coordinate recovery and L2R rollout).
        model = vrpModel(
            num_nodes,
            demands,
            capacity=capacity,
            num_vehicle=num_vehicle,
            backend="l2r",
        )
        baseline_routes = cvrp_nearest_neighbor(coords, demands, capacity)
        baseline_obj = cvrp_cost(baseline_routes, dist)
        rec = {
            "seed": seed,
            "num_nodes": num_nodes,
            "capacity": capacity,
            "num_vehicle": num_vehicle,
            "baseline_obj": float(baseline_obj),
            "baseline_routes": json.dumps(baseline_routes),
            "baseline_route_count": len(baseline_routes),
        }
        try:
            t0 = time.perf_counter()
            result = solve_cvrp_from_model(model, q)
            l2r_time = time.perf_counter() - t0
            rec.update(
                {
                    "ok": True,
                    "l2r_obj": float(result.objective),
                    "l2r_routes": json.dumps([list(r) for r in result.routes]),
                    "l2r_route_count": len(result.routes),
                    "l2r_gap_vs_baseline_pct":
                        (float(result.objective) - baseline_obj) / baseline_obj * 100.0,
                    "l2r_seconds": l2r_time,
                    "mds_kind": result.mds_kind,
                    "cost_shift": float(result.cost_shift),
                    "repair_applied": bool(result.repair_applied),
                    "repair_actions": " | ".join(result.repair_actions),
                    "initial_stress": float(result.initial_stress),
                    "final_stress": float(result.final_stress),
                    "error": "",
                }
            )
            print(
                f"seed={seed:02d}  L2R={result.objective:.6f}  "
                f"baseline={baseline_obj:.6f}  "
                f"diff_vs_baseline={rec['l2r_gap_vs_baseline_pct']:+.2f}%  "
                f"routes={len(result.routes)}/{num_vehicle}  time={l2r_time:.3f}s"
            )
        except Exception as exc:  # keep the failure in the benchmark table
            rec.update(
                {
                    "ok": False,
                    "l2r_obj": "",
                    "l2r_routes": "",
                    "l2r_route_count": "",
                    "l2r_gap_vs_baseline_pct": "",
                    "l2r_seconds": "",
                    "mds_kind": "",
                    "cost_shift": "",
                    "repair_applied": False,
                    "repair_actions": "",
                    "initial_stress": "",
                    "final_stress": "",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"seed={seed:02d}  FAILED: {rec['error']}")
        records.append(rec)

    ok = [r for r in records if r["ok"]]
    if ok:
        diffs = [r["l2r_gap_vs_baseline_pct"] for r in ok]
        print(
            f"Summary CVRP: {len(ok)}/{len(records)} solved; "
            f"L2R vs baseline mean={statistics.mean(diffs):+.2f}% "
            f"(median {statistics.median(diffs):+.2f}%); "
            f"mean L2R time={statistics.mean(r['l2r_seconds'] for r in ok):.3f}s"
        )
    return records


def write_csv(path, records):
    if not records:
        return
    fields = list(dict.fromkeys(k for rec in records for k in rec))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tsp-seeds", type=int, default=20)
    parser.add_argument("--tsp-sizes", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--cvrp-seeds", type=int, default=10)
    parser.add_argument("--skip-tsp", action="store_true")
    parser.add_argument("--skip-cvrp", action="store_true")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    tsp_records = [] if args.skip_tsp else run_tsp(args)
    cvrp_records = [] if args.skip_cvrp else run_cvrp(args)
    write_csv(RESULTS / "tsp_benchmark.csv", tsp_records)
    write_csv(RESULTS / "cvrp_benchmark.csv", cvrp_records)

    print(f"\nSaved CSVs under: {RESULTS}")
    if tsp_records:
        for n in sorted({r["n"] for r in tsp_records}):
            subset = [r for r in tsp_records if r["n"] == n]
            print(
                f"TSP n={n}: {len(subset)} seeds; "
                f"L2R mean gap={statistics.mean(r['l2r_gap_pct'] for r in subset):+.3f}% "
                f"+/- {(statistics.stdev([r['l2r_gap_pct'] for r in subset]) if len(subset) > 1 else 0.0):.3f}%; "
                f"L2R mean time={statistics.mean(r['l2r_seconds'] for r in subset):.3f}s"
            )


if __name__ == "__main__":
    main()
