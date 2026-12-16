"""Verify the self-contained L2R copy bundled inside this PyEPO repository.

These tests intentionally point ``l2r_path`` at ``PyEPO/L2R`` so they do not
depend on a sibling checkout. They use the real bundled checkpoints.
"""

from pathlib import Path

import numpy as np

from pyepo.model.l2r import L2RModel, L2RVRPModel

PYEPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLED_L2R = PYEPO_ROOT / "L2R"


def pairwise(coords):
    coords = np.asarray(coords, dtype=float)
    delta = coords[:, None, :] - coords[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=2))
    np.fill_diagonal(distances, 0.0)
    return distances


def test_bundled_l2r_tree_is_complete():
    for relative in (
        "inference.py",
        "env/TSPEnv.py",
        "model/TSPModel.py",
        "pretrained/cvrp_best.pt",
        "pretrained/tsp_best.pt",
        "LICENSE",
    ):
        assert (BUNDLED_L2R / relative).is_file(), relative
    assert (BUNDLED_L2R / "env" / "CVRPEnv.py").is_file()


def test_bundled_l2r_tsp_solve_without_external_checkout():
    rng = np.random.default_rng(7)
    num_nodes = 8
    coords = rng.uniform(size=(num_nodes, 2))
    costs = pairwise(coords)
    q = costs[np.triu_indices(num_nodes, k=1)]

    model = L2RModel(num_nodes, l2r_path=BUNDLED_L2R)
    assert model._l2r_root == BUNDLED_L2R.resolve()
    model.setObj(q)
    x, obj = model.solve()

    assert model._solver is not None
    assert x.shape == (num_nodes * (num_nodes - 1) // 2,)
    assert np.all((x == 0.0) | (x == 1.0))
    assert x.sum() == num_nodes
    assert obj == float(q @ x)
    assert sorted(model.last_tour) == list(range(num_nodes))
    assert model.last_l2r_input["node_xy"].shape == (1, num_nodes, 2)


def test_bundled_l2r_cvrp_solve_without_external_checkout():
    rng = np.random.default_rng(7)
    num_nodes = 21
    num_customers = num_nodes - 1
    coords = rng.uniform(size=(num_nodes, 2))
    demands = rng.integers(1, 10, size=num_customers)
    costs = pairwise(coords)
    q = costs[np.triu_indices(num_nodes, k=1)]

    model = L2RVRPModel(
        num_nodes=num_nodes,
        demands=demands,
        capacity=50,
        num_vehicle=5,
        l2r_path=BUNDLED_L2R,
    )
    model.setObj(q)
    x, obj = model.solve()

    assert x.shape == (model.num_cost,)
    assert np.all((x == 0.0) | (x == 1.0))
    assert obj == float(q @ x)
    routes = model.last_routes
    assert len(routes) <= model.num_vehicle
    visited = []
    for route in routes:
        assert route[0] == 0 and route[-1] == 0
        customers = route[1:-1]
        assert len(customers) >= 2
        assert sum(float(model.demands[c - 1]) for c in customers) <= 50 + 1e-9
        visited.extend(customers)
    assert sorted(visited) == list(range(1, num_nodes))
