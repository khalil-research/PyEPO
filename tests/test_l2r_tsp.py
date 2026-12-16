"""Integration and correctness tests for the L2R TSP solver.

The tests use the real pretrained L2R TSP checkpoint for end-to-end solves.
They are intentionally small (n=6..10) because this stage validates the
interface and mathematical plumbing, not solver performance.
"""

import itertools
from pathlib import Path

import numpy as np
import pytest
import torch

from pyepo.func.surrogate import SPOPlus
from pyepo.model import tspModel
from pyepo.model.l2r import L2RModel, L2RModel as ExportedL2RModel, L2RSolutionError
from pyepo.model.l2r.tsp_inference import L2RTSPInference

PYEPO_ROOT = Path(__file__).resolve().parents[1]
_EXTERNAL_L2R_ROOT = PYEPO_ROOT.parent / "L2R"
L2R_ROOT = (
    _EXTERNAL_L2R_ROOT
    if (_EXTERNAL_L2R_ROOT / "pretrained").is_dir()
    else PYEPO_ROOT / "L2R"
)
CHECKPOINT = L2R_ROOT / "pretrained" / "tsp_best.pt"


def pairwise(coords):
    coords = np.asarray(coords, dtype=float)
    delta = coords[:, None, :] - coords[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=2))
    np.fill_diagonal(distances, 0.0)
    return distances


def cost_vector(coords):
    distances = pairwise(coords)
    upper = np.triu_indices(len(coords), k=1)
    return distances[upper]


def planar_instance(seed, n=10, dimensions=2):
    rng = np.random.default_rng(seed)
    if dimensions == 2:
        coords = rng.uniform(0.0, 1.0, size=(n, 2))
    else:
        coords = rng.normal(size=(n, dimensions))
    return coords, cost_vector(coords)


def tour_to_vector(model, tour):
    expected = np.zeros(model.num_cost, dtype=float)
    for i in range(model.num_nodes):
        a = int(tour[i])
        b = int(tour[(i + 1) % model.num_nodes])
        expected[model.edge_index[(min(a, b), max(a, b))]] += 1.0
    return expected


def assert_hamiltonian(model, x, tour=None):
    assert x.shape == (model.num_cost,)
    assert np.all((x == 0.0) | (x == 1.0))
    assert int(np.count_nonzero(x)) == model.num_nodes

    degree = np.zeros(model.num_nodes, dtype=int)
    adjacency = {i: [] for i in range(model.num_nodes)}
    for k, (i, j) in enumerate(model.edges):
        if x[k] == 1.0:
            degree[i] += 1
            degree[j] += 1
            adjacency[i].append(j)
            adjacency[j].append(i)
    assert np.all(degree == 2)

    visited = []
    previous = None
    current = 0
    for _ in range(model.num_nodes):
        assert current not in visited, "tour contains a subtour"
        visited.append(current)
        neighbors = adjacency[current]
        nxt = neighbors[0] if neighbors[0] != previous else neighbors[1]
        previous, current = current, nxt
    assert current == 0
    assert sorted(visited) == list(range(model.num_nodes))

    if tour is not None:
        assert sorted(tour) == list(range(model.num_nodes))
        assert np.array_equal(x, tour_to_vector(model, tour))
        assert sorted(visited) == sorted(tour)


@pytest.fixture(scope="module")
def model():
    assert CHECKPOINT.is_file(), f"missing L2R TSP checkpoint: {CHECKPOINT}"
    return L2RModel(10, l2r_path=L2R_ROOT)


def test_cost_vector_matrix_mapping_and_input_validation(model):
    num_nodes = model.num_nodes
    q = np.arange(model.num_cost, dtype=float) / 7.0
    model.setObj(q)

    assert np.array_equal(model.c, q)
    assert model.C.shape == (num_nodes, num_nodes)
    assert np.array_equal(model.C, model.C.T)
    assert np.all(np.diag(model.C) == 0.0)
    for k, (i, j) in enumerate(model.edges):
        assert model.C[i, j] == q[k]
        assert model.edge_index[(i, j)] == k
    assert model.edges == list(itertools.combinations(range(num_nodes), 2))

    q[0] = -1000.0
    assert model.c[0] == 0.0, "setObj must store an independent copy"
    assert np.array_equal(model.C, model.C.T)

    with pytest.raises(ValueError, match="dimension"):
        model.setObj(np.zeros(model.num_cost - 1))
    with pytest.raises(ValueError, match="finite"):
        bad = np.zeros(model.num_cost)
        bad[1] = np.nan
        model.setObj(bad)
    with pytest.raises(ValueError, match="finite"):
        bad = np.zeros(model.num_cost)
        bad[1] = np.inf
        model.setObj(bad)
    with pytest.raises(ValueError):
        L2RModel(2, l2r_path=L2R_ROOT)


def test_l2r_backend_factory_and_export():
    assert ExportedL2RModel is L2RModel
    built = tspModel(5, backend="l2r", l2r_path=L2R_ROOT)
    assert isinstance(built, L2RModel)
    assert built.num_nodes == 5
    assert built.num_cost == 10
    assert isinstance(built._solver, L2RTSPInference)


def test_exact_planar_instance_recovers_geometry_and_skips_stress(model):
    coords, q = planar_instance(seed=7, n=10)
    model.setObj(q)
    x, obj = model.solve()

    assert model.last_mds_kind == "exact_rank_le_2"
    assert model.last_stress_skipped is True
    assert model.last_initial_stress <= 1e-12
    assert model.last_final_stress <= 1e-12
    assert model.last_proxy_coords.shape == (10, 2)
    assert np.isfinite(model.last_proxy_coords).all()
    assert np.allclose(pairwise(model.last_proxy_coords), model.C, atol=1e-8)

    assert_hamiltonian(model, x, model.last_tour)
    assert obj == pytest.approx(float(q @ x), rel=1e-12, abs=1e-12)
    assert isinstance(model._solver, L2RTSPInference)


def test_real_l2r_solve_adapts_input_uniformly_and_returns_valid_tour(model):
    coords, q = planar_instance(seed=1, n=10)
    model.setObj(q)
    x, obj = model.solve()

    solver = model._solver
    assert isinstance(solver, L2RTSPInference)
    assert solver.last_tour == model.last_tour
    assert model.last_proxy_coords.shape == (10, 2)

    # X_star -> X_model is a single uniform scale plus an offset, never
    # independent per-axis scaling.
    offset = model.last_normalization_offset
    scale = model.last_normalization_scale
    assert scale > 0.0
    assert np.allclose(
        model.last_model_coords, (model.last_proxy_coords - offset) / scale
    )
    assert np.allclose(model.last_model_coords.min(axis=0), 0.0)
    assert model.last_model_coords.max(axis=0).max() == pytest.approx(1.0)
    assert model.last_l2r_input["node_xy"].shape == (1, 10, 2)
    assert model.last_l2r_input["node_xy"].dtype == torch.float32
    assert np.allclose(
        model.last_l2r_input["node_xy"][0].cpu().numpy(), model.last_model_coords
    )

    assert_hamiltonian(model, x, model.last_tour)
    tour = model.last_tour
    raw_tour_length = sum(
        np.linalg.norm(coords[tour[i]] - coords[tour[(i + 1) % 10]])
        for i in range(10)
    )
    assert model.last_normalized_tour_distance == pytest.approx(
        raw_tour_length / scale, rel=1e-5, abs=1e-5
    )
    assert obj == pytest.approx(float(q @ x), rel=1e-12, abs=1e-12)
    assert not np.isclose(obj, model.last_normalized_tour_distance)


def test_non_euclidean_instance_has_finite_proxy_and_improves_stress(model):
    _, q = planar_instance(seed=5, n=10, dimensions=3)
    model.setObj(q)
    x, obj = model.solve()

    assert model.last_mds_kind == "psd_rank_gt_2"
    assert model.last_mds_rank == 3
    assert model.last_stress_skipped is False
    assert model.last_proxy_coords.shape == (10, 2)
    assert np.isfinite(model.last_proxy_coords).all()
    assert model.last_final_stress <= model.last_initial_stress + 1e-12
    assert_hamiltonian(model, x, model.last_tour)
    assert obj == pytest.approx(float(q @ x), rel=1e-12, abs=1e-12)


def test_negative_cost_shift_preserves_fixed_edge_tour_order():
    n = 6
    q = np.random.default_rng(42).normal(size=n * (n - 1) // 2)
    assert np.min(q) < 0.0
    shift = max(0.0, -float(np.min(q)))
    q_shifted = q + shift
    assert np.min(q_shifted) >= 0.0

    edge_index = {
        (i, j): k for k, (i, j) in enumerate(itertools.combinations(range(n), 2))
    }
    tours = [(0,) + permutation for permutation in itertools.permutations(range(1, n))]
    vectors = []
    for tour in tours:
        x = np.zeros(len(q))
        for i in range(n):
            a, b = tour[i], tour[(i + 1) % n]
            x[edge_index[(min(a, b), max(a, b))]] += 1.0
        vectors.append(x)

    unshifted = np.array([q @ x for x in vectors])
    shifted = np.array([q_shifted @ x for x in vectors])
    assert np.allclose(shifted, unshifted + n * shift)
    # Equal number of edges per tour means the argmin and complete pairwise
    # ordering are unchanged. Use a stable tie-aware comparison.
    order_unshifted = np.argsort(unshifted, kind="stable")
    order_shifted = np.argsort(shifted, kind="stable")
    assert np.allclose(
        unshifted[order_unshifted], unshifted[order_shifted]
    )


def test_negative_costs_are_shifted_only_for_geometry_and_original_objective_is_returned(
    model,
):
    coords, q = planar_instance(seed=5, n=10)
    q = q.copy()
    q[0] = -0.7
    model.setObj(q)
    original_c = model.c.copy()
    original_C = model.C.copy()
    x, obj = model.solve()

    assert model.last_cost_shift == pytest.approx(0.7)
    assert np.array_equal(model.c, original_c)
    assert np.array_equal(model.C, original_C)
    assert model.last_cost_vector[0] == pytest.approx(-0.7)
    shifted = model.last_shifted_cost_matrix
    expected = model.C + 0.7
    np.fill_diagonal(expected, 0.0)
    assert np.allclose(shifted, expected)
    assert np.all(np.diag(shifted) == 0.0)
    assert model.last_initial_stress >= 0.0
    assert model.last_final_stress <= model.last_initial_stress + 1e-12
    assert_hamiltonian(model, x, model.last_tour)
    assert obj == pytest.approx(float(q @ x), rel=1e-12, abs=1e-12)
    assert obj == model.last_objective


def test_dynamic_costs_do_not_leak_previous_instance_state(model):
    _, q1 = planar_instance(seed=1, n=10)
    coords2, q2 = planar_instance(seed=3, n=10)
    q1 = q1.copy()
    q1[0] = -0.4  # also exercises a nonzero shift on the first solve

    model.setObj(q1)
    x1, obj1 = model.solve()
    first_solver = model._solver
    first_coords = model.last_initial_coords.copy()
    first_tour = list(model.last_tour)

    model.setObj(q2)
    # setObj must immediately clear the previous solve's diagnostics.
    assert model.last_tour is None
    assert model.last_initial_coords is None
    assert model.last_cost_shift is None
    x2, obj2 = model.solve()

    assert model._solver is first_solver, "the pretrained solver must be loaded once"
    assert model.last_cost_shift == 0.0
    assert model.last_tour != first_tour
    assert not np.array_equal(x1, x2)
    assert not np.allclose(pairwise(model.last_initial_coords), pairwise(first_coords))
    assert np.allclose(pairwise(model.last_proxy_coords), model.C, atol=1e-8)
    assert model.last_mds_kind == "exact_rank_le_2"
    assert_hamiltonian(model, x1, first_tour)
    assert_hamiltonian(model, x2, model.last_tour)
    assert obj1 == pytest.approx(float(q1 @ x1), rel=1e-12, abs=1e-12)
    assert obj2 == pytest.approx(float(q2 @ x2), rel=1e-12, abs=1e-12)


def test_invalid_tours_are_rejected(model):
    with pytest.raises(ValueError, match="exactly once"):
        model._tour_to_edge_vector([0, 1, 2])
    with pytest.raises(ValueError, match="exactly once"):
        model._tour_to_edge_vector([0, 1, 2, 3, 4, 5, 6, 7, 8, 8])
    with pytest.raises(ValueError, match="integers"):
        model._tour_to_edge_vector([0.0, 1, 2, 3, 4, 5, 6, 7, 8, 9])


def test_solve_before_setobj_raises():
    fresh = L2RModel(4, l2r_path=L2R_ROOT)
    with pytest.raises(ValueError, match="setObj"):
        fresh.solve()


def test_spo_plus_forward_backward_smoke():
    n = 6
    model = L2RModel(n, l2r_path=L2R_ROOT)
    coords, q = planar_instance(seed=11, n=n)

    best = None
    for permutation in itertools.permutations(range(1, n)):
        tour = (0,) + permutation
        cost = sum(
            np.linalg.norm(coords[tour[i]] - coords[tour[(i + 1) % n]])
            for i in range(n)
        )
        if best is None or cost < best[0]:
            best = (cost, tour)
    true_tour = best[1]
    w = tour_to_vector(model, true_tour)
    z = float(q @ w)

    cp = (torch.tensor(q, dtype=torch.float64).unsqueeze(0) * 1.2).detach()
    cp.requires_grad_(True)
    c = torch.tensor(q, dtype=torch.float64).unsqueeze(0)
    w_t = torch.tensor(w, dtype=torch.float64).unsqueeze(0)
    z_t = torch.tensor([z], dtype=torch.float64)
    loss = SPOPlus(model, processes=1)(cp, c, w_t, z_t)
    assert torch.isfinite(loss).all()
    assert loss.item() >= -1e-6
    loss.backward()
    assert cp.grad is not None
    assert torch.isfinite(cp.grad).all()
    # A zero gradient is legitimate here: the L2R heuristic may return the
    # same tour as the true optimum on this small perturbation. The smoke test
    # verifies that PyEPO's standard SPO+ forward/backward path works end to
    # end, not that the heuristic subgradient is theoretically exact.


def test_failed_l2r_rollout_is_reported_as_heuristic_failure(monkeypatch, model):
    coords, q = planar_instance(seed=7, n=10)
    model.setObj(q)

    def broken_solve(_coords):
        raise RuntimeError("simulated network failure")

    monkeypatch.setattr(model._solver, "solve", broken_solve)
    with pytest.raises(L2RSolutionError, match="heuristic failure"):
        model.solve()
