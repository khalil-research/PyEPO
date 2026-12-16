"""Small single-instance demo showing L2R's actual output and quality signal.

Run from the PyEPO root:

    C:\\Users\\spsye\\PyEPO\\.venv\\Scripts\\python.exe show_l2r_effect.py

It does two things:
1. TSP-10: compares the L2R tour with the exact optimal tour and reports the gap.
2. CVRP-20: prints the L2R routes and original-cost objective, and plots them.

The plots are saved next to this script. This is a visualization of one fixed
demo instance, not a systematic benchmark of the method.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pyepo.model import vrpModel
from pyepo.model.l2r import L2RModel, solve_from_model

ROOT = Path(__file__).resolve().parent


def pairwise(coords):
    coords = np.asarray(coords, dtype=float)
    delta = coords[:, None, :] - coords[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=2))
    np.fill_diagonal(distances, 0.0)
    return distances


def exact_tsp(coords):
    """Held-Karp exact TSP for the small 10-node demo, fixed start 0."""
    dist = pairwise(coords)
    n = len(coords)
    full = (1 << n) - 1
    inf = float("inf")
    dp = [[inf] * n for _ in range(1 << n)]
    parent = [[-1] * n for _ in range(1 << n)]
    dp[1][0] = 0.0
    for mask in range(1 << n):
        for last in range(n):
            current = dp[mask][last]
            if current == inf:
                continue
            remaining = full ^ mask
            for nxt in range(1, n):
                if remaining & (1 << nxt):
                    new_mask = mask | (1 << nxt)
                    candidate = current + dist[last][nxt]
                    if candidate < dp[new_mask][nxt] - 1e-12:
                        dp[new_mask][nxt] = candidate
                        parent[new_mask][nxt] = last
    end = min(range(1, n), key=lambda i: dp[full][i] + dist[i][0])
    best = dp[full][end] + dist[end][0]
    order = [end]
    mask = full
    last = end
    while True:
        prev = parent[mask][last]
        if prev < 0:
            break
        mask ^= 1 << last
        order.append(prev)
        last = prev
    order.reverse()
    order.append(0)
    return float(best), order


def draw_tsp(ax, coords, tour, title, color):
    closed = list(tour)
    if closed[0] != closed[-1]:
        closed.append(closed[0])
    for i, j in zip(closed[:-1], closed[1:]):
        ax.plot(
            [coords[i, 0], coords[j, 0]],
            [coords[i, 1], coords[j, 1]],
            color=color,
            linewidth=1.5,
            alpha=0.85,
        )
    ax.scatter(coords[:, 0], coords[:, 1], c="#1f77b4", s=55, zorder=3)
    for i, (x, y) in enumerate(coords):
        ax.annotate(str(i), (x, y), xytext=(5, 5), textcoords="offset points")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)


def main():
    # ---------- TSP-10: L2R vs exact optimum ----------
    rng = np.random.default_rng(7)
    n = 10
    coords = rng.uniform(0.0, 1.0, size=(n, 2))
    dist = pairwise(coords)
    q = dist[np.triu_indices(n, k=1)]

    tsp_model = L2RModel(n)
    tsp_model.setObj(q)
    x, objective = tsp_model.solve()
    tsp_tour = list(tsp_model.last_tour)
    optimum, optimal_tour = exact_tsp(coords)
    gap_percent = (objective - optimum) / optimum * 100.0

    print("=== TSP-10 (seed=7) ===")
    print("L2R tour:        ", tsp_tour)
    print("Exact tour:      ", optimal_tour)
    print(f"L2R objective:    {objective:.6f}")
    print(f"Exact optimum:    {optimum:.6f}")
    print(f"Optimality gap:   {gap_percent:+.2f}%")
    print(f"q @ x check:      {float(q @ x):.6f}")
    print("MDS kind:         ", tsp_model.last_mds_kind)
    print("stress (initial -> final):",
          f"{tsp_model.last_initial_stress:.6g} -> {tsp_model.last_final_stress:.6g}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    draw_tsp(axes[0], coords, tsp_tour,
             f"L2R tour  cost={objective:.4f}", "#d62728")
    draw_tsp(axes[1], coords, optimal_tour[:-1],
             f"Exact optimum  cost={optimum:.4f}", "#2ca02c")
    fig.suptitle("TSP-10: L2R proxy-coordinate inference vs exact optimum")
    fig.tight_layout()
    tsp_path = ROOT / "l2r_effect_tsp.png"
    fig.savefig(tsp_path, dpi=160)
    plt.close(fig)

    # ---------- CVRP-20: route visualization ----------
    rng = np.random.default_rng(7)
    num_nodes = 20
    cvrp_coords = rng.uniform(0.0, 1.0, size=(num_nodes, 2))
    demands = rng.integers(1, 10, size=num_nodes - 1)
    cvrp_dist = pairwise(cvrp_coords)
    C = cvrp_dist - 1.0
    np.fill_diagonal(C, 0.0)
    q_cvrp = C[np.triu_indices(num_nodes, k=1)]

    cvrp_model = vrpModel(
        num_nodes,
        demands,
        capacity=50,
        num_vehicle=10,
        backend="l2r",
    )
    result = solve_from_model(cvrp_model, q_cvrp)
    x_cvrp = result.decision_vector
    objective_cvrp = result.objective
    routes = result.routes

    print("\n=== CVRP-20 (seed=7, original costs include a -1 edge shift) ===")
    print("Routes:", routes)
    print("Number of routes:", len(routes))
    print(f"Objective q @ w:  {objective_cvrp:.6f}")
    print(f"Route count/vehicle limit: {len(routes)} / {cvrp_model.num_vehicle}")
    for i, route in enumerate(routes):
        load = sum(float(demands[customer - 1]) for customer in route[1:-1])
        print(f"  route {i + 1}: {route}  load={load:.0f}/{cvrp_model.capacity}")
    print("q @ w check:      ", f"{float(q_cvrp @ x_cvrp):.6f}")
    print("Cost shift (geometry only):", f"{result.cost_shift:.6f}")
    print("MDS branch:", result.mds_kind)
    print("Proxy coords shape:", tuple(result.refined_coords.shape))
    print("Stress (initial -> final):",
          f"{result.initial_stress:.6g} -> {result.final_stress:.6g}")

    fig, ax = plt.subplots(figsize=(7, 6))
    for i, route in enumerate(routes):
        route_coords = cvrp_coords[route]
        ax.plot(
            route_coords[:, 0],
            route_coords[:, 1],
            marker="o",
            markersize=4,
            linewidth=1.5,
            label=f"route {i + 1}",
        )
    ax.scatter(
        cvrp_coords[0, 0], cvrp_coords[0, 1],
        marker="*", s=220, c="black", zorder=4, label="depot 0",
    )
    for i, (x, y) in enumerate(cvrp_coords[1:], start=1):
        ax.annotate(str(i), (x, y), xytext=(4, 4), textcoords="offset points")
    ax.set_title(
        f"CVRP-20 L2R routes: {len(routes)} routes, "
        f"objective={objective_cvrp:.4f}"
    )
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    cvrp_path = ROOT / "l2r_effect_cvrp.png"
    fig.savefig(cvrp_path, dpi=160)
    plt.close(fig)

    print("\nSaved plots:")
    print(" ", tsp_path)
    print(" ", cvrp_path)
    print("\nNote: these are two fixed demo instances. The TSP gap is exact for")
    print("this instance; the CVRP plot shows feasibility and objective, not an")
    print("optimality guarantee. L2R still searches normalized proxy distances.")


if __name__ == "__main__":
    main()
