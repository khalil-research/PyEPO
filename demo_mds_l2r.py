"""Minimal runnable demo: cost vector q -> shift -> MDS -> stress -> L2R -> (w, qᵀw).

Run from the PyEPO root with the project virtual environment:

    C:\\Users\\spsye\\PyEPO\\.venv\\Scripts\\python.exe demo_mds_l2r.py

The 20-node instance is a small deterministic CVRP instance. Its original
cost matrix is a 2D Euclidean distance matrix with one unit subtracted from
every off-diagonal edge, so it contains negative costs. The pipeline shifts
that matrix for geometric processing only; stress refinement runs on the
shifted proxy, and the reported route cost and objective are evaluated on
the original (negative) cost vector q. L2R still searches using the 2D
Euclidean proxy geometry, not the arbitrary original costs.
"""

from pathlib import Path

import numpy as np

from pyepo.model import vrpModel
from pyepo.model.l2r import solve_from_model


def build_demo_instance():
    """Return (C, demands, q): dense original cost matrix, demands, edge costs."""
    rng = np.random.default_rng(7)
    coords = rng.uniform(0.0, 1.0, size=(20, 2))
    demands = rng.integers(1, 10, size=19)

    delta = coords[:, None, :] - coords[None, :, :]
    euclidean = np.sqrt(np.sum(delta * delta, axis=2))
    np.fill_diagonal(euclidean, 0.0)

    C = euclidean - 1.0
    np.fill_diagonal(C, 0.0)

    upper = np.triu_indices(20, k=1)
    q = C[upper]
    return C, demands, q


def main():
    pyepo_root = Path(__file__).resolve().parent
    l2r_root = pyepo_root.parent / "L2R"
    checkpoint = l2r_root / "pretrained" / "cvrp_best.pt"
    if not checkpoint.is_file():
        raise SystemExit(f"Missing L2R checkpoint: {checkpoint}")

    C, demands, q = build_demo_instance()
    model = vrpModel(
        20,
        demands,
        capacity=50,
        num_vehicle=10,
        backend="l2r",
        l2r_path=l2r_root,
        checkpoint_path=checkpoint,
    )

    # q is the PyEPO cost vector (upper-triangle edge order). setObj builds C;
    # the pipeline shifts negative costs for geometry, does MDS -> stress
    # refinement -> L2R input -> native L2R, and reports (w, q^T w).
    result = solve_from_model(model, q)
    x = np.asarray(model.routes_to_x(result.routes), dtype=np.float64)

    print("Original q: shape", q.shape, "min =", float(q.min()), "max =", float(q.max()))
    print("Original C:", result.cost_matrix.shape, "min =", float(result.cost_matrix.min()))
    print("Cost shift (geometry only):", f"{result.cost_shift:.6f}")
    print("MDS branch:", result.mds_kind)
    print("Geometry C min:", float(result.geometry_cost_matrix.min()))
    print("X0 shape:", result.initial_coords.shape)
    print("Initial stress:", f"{result.initial_stress:.6f}")
    print("X* shape:", result.refined_coords.shape)
    print("Final stress:", f"{result.final_stress:.6f}")
    print("Stress refinement skipped:", result.initial_stress == result.final_stress)

    adapted = result.l2r_input
    print("L2R raw coords:", adapted.coords.shape, adapted.coords.dtype)
    print(
        "L2R normalization: (coords - offset) / uniform_scale; scale =",
        f"{adapted.xy_scale:.6f}",
    )
    print(
        "L2R normalized axis ranges:",
        np.ptp(adapted.normalized_coords, axis=0).round(6).tolist(),
    )
    print(
        "L2R tensors: depot_xy", tuple(adapted.depot_xy.shape),
        "node_xy", tuple(adapted.node_xy.shape),
        "node_demand", tuple(adapted.node_demand.shape),
    )
    print("Routes:", result.routes)
    print("Decision vector w shape:", result.decision_vector.shape,
          "ones =", int(result.decision_vector.sum()))
    print("q^T w:", f"{result.objective:.6f}")
    print("Route cost under original C:", f"{result.route_cost:.6f}")
    print("PyEPO objective q @ w:", f"{float(q @ x):.6f}")
    print("Customers visited:", len({i for route in result.routes for i in route[1:-1]}))

    # The proxy coordinates only approximate the perturbed cost matrix; the
    # route above is still priced with the untouched original C.
    proxy_cost = sum(
        np.linalg.norm(
            result.refined_coords[i] - result.refined_coords[j]
        )
        for route in result.routes
        for i, j in zip(route[:-1], route[1:])
    )
    print("Route length in 2D proxy geometry:", f"{proxy_cost:.6f}")
    print(
        "Note: L2R searches proxy Euclidean distances; the cost reported "
        "above is evaluated on the original cost matrix."
    )


if __name__ == "__main__":
    main()
