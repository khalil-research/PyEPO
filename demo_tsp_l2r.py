"""Minimal end-to-end demo: PyEPO cost vector -> L2R TSP inference.

Run from the PyEPO repository root:

    C:\\Users\\spsye\\PyEPO\\.venv\\Scripts\\python.exe demo_tsp_l2r.py

No training is involved. The L2R checkpoint at
``../L2R/pretrained/tsp_best.pt`` is loaded once and the resulting tour is
evaluated with the original PyEPO cost vector.
"""

from pathlib import Path

import numpy as np

from pyepo.model.l2r import L2RModel

PYEPO_ROOT = Path(__file__).resolve().parent
L2R_ROOT = PYEPO_ROOT.parent / "L2R"

NUM_NODES = 10
SEED = 7


def main():
    rng = np.random.default_rng(SEED)
    coords = rng.uniform(0.0, 1.0, size=(NUM_NODES, 2))

    # PyEPO TSP cost layout: undirected edges (i, j), i < j, in
    # itertools.combinations(range(num_nodes), 2) order.
    distances = np.sqrt(
        ((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2)
    )
    q = distances[np.triu_indices(NUM_NODES, k=1)]

    model = L2RModel(NUM_NODES, l2r_path=L2R_ROOT)
    model.setObj(q)
    x, obj = model.solve()

    print("nodes:", NUM_NODES, "cost entries (edges):", model.num_cost)
    print("tour:", model.last_tour)
    print("decision vector x:", x)
    print("selected edges:", int(x.sum()))
    print("objective z = q @ x:", obj)
    print("original objective check:", float(np.dot(q, x)))
    print("MDS kind:", model.last_mds_kind)
    print("initial stress:", model.last_initial_stress)
    print("final stress:", model.last_final_stress)
    print("stress skipped:", model.last_stress_skipped)
    print("normalization scale:", model.last_normalization_scale)
    print(
        "model coordinate range:",
        model.last_model_coords.min(axis=0),
        model.last_model_coords.max(axis=0),
    )
    print("L2R normalized tour distance:", model.last_normalized_tour_distance)
    print("PyEPO feasible tour:", model.getTour(x))
    assert obj == float(np.dot(q, x))
    assert np.all((x == 0.0) | (x == 1.0))
    assert sorted(model.last_tour) == list(range(NUM_NODES))


if __name__ == "__main__":
    main()
