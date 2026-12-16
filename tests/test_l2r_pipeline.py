import math
from pathlib import Path

import numpy as np
import pytest
import torch

from pyepo.model import vrpModel
from pyepo.model.l2r import (
    L2RGeometryError,
    L2RSolutionError,
    L2RVRPModel,
    adapt_l2r_input,
    classical_mds,
    refine_stress,
    run_l2r,
    solve_from_model,
    solve_pipeline,
    stress,
    stress_gradient,
)

PYEPO_ROOT = Path(__file__).resolve().parents[1]
_EXTERNAL_L2R_ROOT = PYEPO_ROOT.parent / "L2R"
L2R_ROOT = (
    _EXTERNAL_L2R_ROOT
    if (_EXTERNAL_L2R_ROOT / "pretrained").is_dir()
    else PYEPO_ROOT / "L2R"
)
CHECKPOINT = L2R_ROOT / "pretrained" / "cvrp_best.pt"


def pairwise(coords):
    coords = np.asarray(coords, dtype=float)
    delta = coords[:, None, :] - coords[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=2))
    np.fill_diagonal(distances, 0.0)
    return distances


def official_instance(seed=7, n=20):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 1.0, size=(n, 2))
    demands = rng.integers(1, 10, size=n - 1)
    return coords, demands


def assert_basic_cvrp_feasible(routes, demands, capacity, num_vehicle, num_nodes):
    assert isinstance(routes, list) and routes
    assert len(routes) <= num_vehicle
    visited = []
    for route in routes:
        assert route[0] == 0 and route[-1] == 0
        customers = route[1:-1]
        assert len(customers) >= 2, "single-customer routes are forbidden"
        assert len(set(customers)) == len(customers)
        assert all(1 <= customer < num_nodes for customer in customers)
        load = sum(float(demands[customer - 1]) for customer in customers)
        assert load <= capacity + 1e-9
        visited.extend(customers)
    assert sorted(visited) == list(range(1, num_nodes))


def original_route_cost(C, routes):
    return sum(
        float(C[i, j]) for route in routes for i, j in zip(route[:-1], route[1:])
    )


@pytest.fixture(scope="module")
def solver():
    assert CHECKPOINT.is_file(), f"missing L2R checkpoint: {CHECKPOINT}"
    _, demands = official_instance(seed=7)
    model = L2RVRPModel(
        num_nodes=20,
        demands=demands,
        capacity=50,
        num_vehicle=10,
        l2r_path=L2R_ROOT,
        checkpoint_path=CHECKPOINT,
    )
    return model._get_solver()


class NormalizationCheckingSolver:
    def __init__(self):
        self.last_coordinate_scale = None
        self.last_coordinate_offset = None
        self.last_call = None
        self.corrupt_scale = False

    def solve(self, coords, demands, capacity):
        self.last_call = (np.array(coords, copy=True), np.array(demands, copy=True), capacity)
        scaling = np.max(np.max(coords, axis=0) - np.min(coords, axis=0))
        self.last_coordinate_scale = float(scaling if scaling > 0 else 1.0)
        if self.corrupt_scale:
            self.last_coordinate_scale *= 2.0
        self.last_coordinate_offset = np.min(coords, axis=0).copy()
        return [[0, 1, 2, 0], [0, 3, 4, 0]]


class FixedRouteSolver:
    """Small deterministic solver used to test geometry branches directly."""

    def __init__(self, routes):
        self.routes = routes

    def solve(self, coords, demands, capacity):
        return self.routes


# --- Classical MDS -------------------------------------------------------


def test_classical_mds_recovers_simple_two_dimensional_distances():
    coords = np.array(
        [[0.0, 0.0], [2.0, 1.0], [-1.0, 3.0], [4.0, -2.0], [0.5, 0.5], [1.5, 2.5]]
    )
    C = pairwise(coords)
    C_before = C.copy()

    X0 = classical_mds(C)

    assert X0.shape == (len(coords), 2)
    assert X0.dtype == np.float64
    assert np.allclose(pairwise(X0), C, atol=1e-10)
    assert np.array_equal(C, C_before), "MDS must not modify the input matrix"
    assert np.allclose(X0.mean(axis=0), 0.0, atol=1e-10)


def test_classical_mds_pads_missing_directions_with_zeros():
    collinear = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [4.0, 0.0]])
    X0 = classical_mds(pairwise(collinear))
    assert X0.shape == (4, 2)
    assert np.allclose(pairwise(X0), pairwise(collinear), atol=1e-10)
    assert np.allclose(X0[:, 1], 0.0, atol=1e-10)

    repeated = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    Xr = classical_mds(pairwise(repeated))
    assert Xr.shape == (4, 2)
    assert np.isfinite(Xr).all()
    assert np.allclose(pairwise(Xr), pairwise(repeated), atol=1e-10)


def test_classical_mds_all_zero_cost_and_non_euclidean_input_are_stable():
    zeros = np.zeros((4, 4))
    X_zero = classical_mds(zeros)
    assert np.array_equal(X_zero, np.zeros((4, 2)))

    # A 3-dimensional Euclidean distance matrix is accepted as a non-2D
    # distance input and embedded by the best 2D projection.
    rng = np.random.default_rng(11)
    coords_3d = rng.normal(size=(6, 3))
    D3 = np.sqrt(np.sum((coords_3d[:, None] - coords_3d[None, :]) ** 2, axis=2))
    X0 = classical_mds(D3)
    assert X0.shape == (6, 2)
    assert np.isfinite(X0).all()
    assert stress(D3, X0) >= 0.0


@pytest.mark.parametrize(
    "bad_matrix",
    [
        np.array([[0.0, -1.0], [-1.0, 0.0]]),
        np.array([[0.0, 1.0], [2.0, 0.0]]),
        np.array([[1.0, 1.0], [1.0, 0.0]]),
        np.array([[0.0, np.nan], [np.nan, 0.0]]),
        np.array([[0.0, np.inf], [np.inf, 0.0]]),
        np.zeros((2, 3)),
        np.array([[0.0, 1.0j], [-1.0j, 0.0]]),
    ],
)
def test_classical_mds_rejects_invalid_cost_matrix(bad_matrix):
    with pytest.raises(L2RGeometryError):
        classical_mds(bad_matrix)


# --- Uniform stress refinement ------------------------------------------


def test_stress_value_and_gradient_on_two_nodes():
    C = np.array([[0.0, 3.0], [3.0, 0.0]])
    X = np.array([[0.0, 0.0], [1.0, 0.0]])
    assert stress(C, X) == pytest.approx(4.0)
    assert np.allclose(stress_gradient(C, X), [[4.0, 0.0], [-4.0, 0.0]])


def test_stress_gradient_matches_central_finite_differences():
    rng = np.random.default_rng(19)
    X = rng.normal(size=(5, 2))
    raw = rng.uniform(0.5, 3.0, size=(5, 5))
    C = 0.5 * (raw + raw.T)
    np.fill_diagonal(C, 0.0)

    analytic = stress_gradient(C, X)
    eps = 1e-6
    finite_difference = np.zeros_like(X)
    for i in range(len(X)):
        for axis in range(2):
            plus = X.copy()
            minus = X.copy()
            plus[i, axis] += eps
            minus[i, axis] -= eps
            finite_difference[i, axis] = (
                stress(C, plus) - stress(C, minus)
            ) / (2.0 * eps)

    assert np.allclose(analytic, finite_difference, rtol=1e-6, atol=1e-6)
    assert np.max(np.abs(analytic - finite_difference)) < 1e-5


def test_stress_refinement_never_increases_and_improves_noneuclidean_cost():
    C = np.array(
        [
            [0.0, 2.0, 3.0, 3.0],
            [2.0, 0.0, 2.0, 4.0],
            [3.0, 2.0, 0.0, 3.0],
            [3.0, 4.0, 3.0, 0.0],
        ]
    )
    X0 = classical_mds(C)
    before = stress(C, X0)

    result = refine_stress(C, X0, max_iter=200, tolerance=1e-10)

    assert result.coords.shape == (4, 2)
    assert result.initial_stress == pytest.approx(before)
    assert result.final_stress <= result.initial_stress + 1e-15
    assert result.final_stress < result.initial_stress
    assert result.final_stress == pytest.approx(stress(C, result.coords))
    assert not result.skipped
    assert result.n_evaluations >= 1


def test_stress_refinement_skips_exact_euclidean_initial_coordinates():
    coords = np.random.default_rng(23).uniform(-2.0, 2.0, size=(7, 2))
    C = pairwise(coords)
    X0 = classical_mds(C)

    result = refine_stress(C, X0)

    assert result.skipped is True
    assert result.n_iterations == 0
    assert result.final_stress == pytest.approx(result.initial_stress)
    assert np.allclose(result.coords, X0)
    assert np.isfinite(result.final_stress)


def test_stress_refinement_handles_coincident_coordinates_without_nan():
    C = np.array(
        [
            [0.0, 2.0, 3.0, 3.0],
            [2.0, 0.0, 2.0, 4.0],
            [3.0, 2.0, 0.0, 3.0],
            [3.0, 4.0, 3.0, 0.0],
        ]
    )
    X0 = np.zeros((4, 2))
    gradient = stress_gradient(C, X0)
    assert np.isfinite(gradient).all()

    result = refine_stress(C, X0, max_iter=5, tolerance=1e-9)
    assert np.isfinite(result.coords).all()
    assert np.isfinite(result.final_stress)
    assert result.final_stress <= result.initial_stress + 1e-15

    with pytest.raises(ValueError):
        refine_stress(C, np.zeros((5, 2)))


# --- L2R input adaptation and run wrapper -------------------------------


def test_adapt_l2r_input_uses_uniform_scale_and_native_tensor_shapes():
    coords = np.array(
        [[10.0, 5.0], [14.0, 7.0], [12.0, 10.0], [16.0, 5.0]]
    )
    instance = {"demands": [2.0, 5.0, 9.0], "capacity": 10.0, "num_vehicle": 3}
    coords_before = coords.copy()

    adapted = adapt_l2r_input(coords, instance, device="cpu")

    xy_min = np.array([10.0, 5.0])
    scale = 6.0
    expected_normalized = (coords - xy_min) / scale
    assert np.allclose(adapted.normalized_coords, expected_normalized)
    assert adapted.xy_scale == pytest.approx(scale)
    assert np.allclose(adapted.xy_offset, xy_min)
    # The larger axis spans [0, 1]; the other axis keeps the same scale.
    assert adapted.normalized_coords[:, 0].max() == pytest.approx(1.0)
    assert adapted.normalized_coords[:, 1].max() == pytest.approx(5.0 / 6.0)
    assert adapted.depot_xy.shape == (1, 1, 2)
    assert adapted.node_xy.shape == (1, 3, 2)
    assert adapted.node_demand.shape == (1, 3)
    assert adapted.depot_xy.dtype == adapted.node_xy.dtype == adapted.node_demand.dtype
    assert adapted.node_demand.dtype == torch.float32
    assert adapted.depot_xy.device.type == "cpu"
    assert np.allclose(
        adapted.node_demand[0].numpy(), [0.2, 0.5, 0.9], atol=1e-7
    )
    assert np.allclose(adapted.depot_xy[0, 0].numpy(), expected_normalized[0])
    assert np.allclose(adapted.node_xy[0].numpy(), expected_normalized[1:])
    assert set(adapted.validation_data) == {"depot_xy", "node_xy", "node_demand"}
    assert np.array_equal(coords, coords_before)


def test_adapt_l2r_input_rejects_invalid_shapes_and_demands():
    valid_instance = {"demands": [1.0, 2.0], "capacity": 5.0, "num_vehicle": 2}
    with pytest.raises(ValueError):
        adapt_l2r_input(np.zeros((4, 2)), valid_instance)
    with pytest.raises(ValueError):
        adapt_l2r_input(
            np.array([[0.0, 0.0], [np.nan, 0.0], [1.0, 1.0]]), valid_instance
        )
    with pytest.raises(ValueError):
        adapt_l2r_input(
            np.zeros((3, 2)), {"demands": [1.0, 6.0], "capacity": 5.0, "num_vehicle": 2}
        )


def test_run_l2r_uses_native_solver_and_checks_normalization():
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]])
    instance = {"demands": [1.0, 1.0, 1.0, 1.0], "capacity": 3.0, "num_vehicle": 2}
    adapted = adapt_l2r_input(coords, instance)
    stub = NormalizationCheckingSolver()

    routes = run_l2r(adapted, stub)

    assert routes == [[0, 1, 2, 0], [0, 3, 4, 0]]
    assert np.array_equal(stub.last_call[0], coords)
    assert stub.last_call[2] == 3.0
    stub.corrupt_scale = True
    with pytest.raises(RuntimeError):
        run_l2r(adapted, stub)


# --- Real end-to-end L2R pipeline ---------------------------------------


def test_pipeline_real_l2r_on_euclidean_cost_matrix(solver):
    coords, demands = official_instance(seed=7)
    C = pairwise(coords)
    C_before = C.copy()
    instance = {
        "demands": demands,
        "capacity": 50.0,
        "num_vehicle": 10,
        "device": "cpu",
    }

    result = solve_pipeline(C, instance, solver)

    assert np.array_equal(C, C_before)
    assert result.cost_matrix is not C
    assert np.array_equal(result.cost_matrix, C)
    assert result.initial_coords.shape == result.refined_coords.shape == (20, 2)
    assert result.final_stress <= result.initial_stress + 1e-15
    assert result.initial_stress < 1e-12
    assert np.allclose(pairwise(result.refined_coords), C, atol=1e-10)
    assert result.l2r_input.coords.shape == (20, 2)
    assert result.l2r_input.depot_xy.shape == (1, 1, 2)
    assert result.l2r_input.node_xy.shape == (1, 19, 2)
    assert result.l2r_input.node_demand.shape == (1, 19)
    assert_basic_cvrp_feasible(result.routes, demands, 50.0, 10, 20)
    expected_cost = original_route_cost(C, result.routes)
    assert result.route_cost == pytest.approx(expected_cost)
    assert math.isfinite(result.route_cost)
    assert result.mds_kind == "exact_rank_le_2"
    assert result.cost_shift == 0.0
    assert np.array_equal(result.geometry_cost_matrix, C)
    upper = np.triu_indices(20, k=1)
    expected_w = np.zeros(len(C[upper]), dtype=np.float64)
    for route in result.routes:
        for i, j in zip(route[:-1], route[1:]):
            key = (min(i, j), max(i, j))
            idx = np.flatnonzero((upper[0] == key[0]) & (upper[1] == key[1]))
            assert len(idx) == 1
            expected_w[idx[0]] += 1.0
    assert np.array_equal(result.cost_vector, C[upper])
    assert np.array_equal(result.decision_vector, expected_w)
    assert set(np.unique(result.decision_vector)) <= {0.0, 1.0}
    assert result.objective == pytest.approx(result.route_cost)
    assert result.objective == pytest.approx(float(result.cost_vector @ result.decision_vector))


def test_pipeline_uses_stress_refinement_and_original_cost_for_noneuclidean(solver):
    coords, demands = official_instance(seed=7)
    rng = np.random.default_rng(7)
    rng.uniform(0.0, 1.0, size=(20, 2))
    rng.integers(1, 10, size=19)
    perturbation = 0.05 * rng.uniform(-1.0, 1.0, size=(20, 20))
    perturbation = 0.5 * (perturbation + perturbation.T)
    np.fill_diagonal(perturbation, 0.0)
    C = pairwise(coords) + perturbation
    assert np.min(C) >= 0.0
    instance = {
        "demands": demands,
        "capacity": 50.0,
        "num_vehicle": 10,
        "device": "cpu",
    }

    result = solve_pipeline(C, instance, solver)

    assert result.initial_stress > 1e-6, "this instance should not be exactly 2D Euclidean"
    assert result.final_stress <= result.initial_stress + 1e-15
    assert result.final_stress < result.initial_stress
    assert result.final_stress == pytest.approx(stress(C, result.refined_coords))
    assert np.allclose(
        pairwise(result.l2r_input.coords), pairwise(result.refined_coords)
    )
    assert not np.allclose(pairwise(result.l2r_input.coords), C, atol=1e-3)
    assert_basic_cvrp_feasible(result.routes, demands, 50.0, 10, 20)
    original_cost = original_route_cost(C, result.routes)
    proxy_cost = original_route_cost(pairwise(result.refined_coords), result.routes)
    assert result.route_cost == pytest.approx(original_cost)
    assert not math.isclose(original_cost, proxy_cost, rel_tol=1e-9, abs_tol=1e-9)
    assert result.mds_kind in {
        "psd_rank_gt_2",
        "non_psd_positive_truncation",
    }
    assert result.cost_shift == 0.0
    assert result.objective == pytest.approx(original_cost)
    assert result.objective == pytest.approx(float(result.cost_vector @ result.decision_vector))


def test_solve_from_model_uses_pyepo_cost_vector_and_edge_order(solver):
    coords, demands = official_instance(seed=7)
    C = pairwise(coords)
    upper = np.triu_indices(20, k=1)
    c = C[upper]

    # The model's setObj reuses PyEPO's edge ordering; the pipeline receives
    # the resulting matrix and maps it back to the cost vector via routes.
    model = L2RVRPModel(
        num_nodes=20,
        demands=demands,
        capacity=50,
        num_vehicle=10,
        l2r_path=L2R_ROOT,
        checkpoint_path=CHECKPOINT,
    )
    result = solve_from_model(model, c, solver=solver)
    model.setObj(c)
    x = model.routes_to_x(result.routes)

    assert np.array_equal(result.cost_matrix, model.C)
    assert np.array_equal(result.cost_matrix[upper], c)
    assert result.l2r_input.coords.shape == (20, 2)
    assert np.allclose(pairwise(result.refined_coords), C, atol=1e-10)
    assert_basic_cvrp_feasible(result.routes, demands, 50.0, 10, 20)
    assert result.route_cost == pytest.approx(float(c @ x))
    assert result.route_cost == pytest.approx(original_route_cost(C, result.routes))


def test_solve_from_model_works_through_registered_backend_factory():
    rng = np.random.default_rng(7)
    coords = rng.uniform(0.0, 1.0, size=(21, 2))
    demands = rng.integers(1, 10, size=20)
    C = pairwise(coords)
    upper = np.triu_indices(21, k=1)
    c = C[upper]

    model = vrpModel(
        21,
        demands,
        capacity=50,
        num_vehicle=5,
        backend="l2r",
        l2r_path=L2R_ROOT,
        checkpoint_path=CHECKPOINT,
    )
    result = solve_from_model(model, c)
    x = model.routes_to_x(result.routes)

    assert type(model).__name__ == "L2RVRPModel"
    assert np.array_equal(result.cost_matrix[upper], c)
    assert result.l2r_input.coords.shape == (21, 2)
    assert_basic_cvrp_feasible(result.routes, demands, 50.0, 5, 21)
    assert result.route_cost == pytest.approx(float(c @ x))
    assert result.l2r_input.xy_scale > 0.0
    assert np.allclose(
        result.l2r_input.normalized_coords,
        (result.l2r_input.coords - result.l2r_input.xy_offset)
        / result.l2r_input.xy_scale,
    )


def test_pipeline_rejects_invalid_cost_before_using_solver():
    instance = {"demands": [1.0], "capacity": 2.0, "num_vehicle": 1}
    with pytest.raises(L2RGeometryError):
        solve_pipeline(
            np.array([[0.0, np.nan], [np.nan, 0.0]]),
            instance,
            solver=None,
        )
    with pytest.raises(L2RGeometryError):
        solve_pipeline(
            np.array([[0.0, 1.0], [2.0, 0.0]]),
            instance,
            solver=None,
        )


# --- Spectral branch classification and negative-cost shift -------------


def test_pipeline_classifies_psd_rank_gt_2_and_non_psd_branches():
    # PSD, rank 3: Euclidean distances from 3D points.
    rng = np.random.default_rng(11)
    coords_3d = rng.normal(size=(6, 3))
    D3 = pairwise(coords_3d)
    instance6 = {
        "demands": [1.0, 1.0, 1.0, 1.0, 1.0],
        "capacity": 5.0,
        "num_vehicle": 1,
    }
    result3 = solve_pipeline(
        D3, instance6, FixedRouteSolver([[0, 1, 2, 3, 4, 5, 0]]), max_iter=50
    )
    assert result3.mds_kind == "psd_rank_gt_2"
    assert result3.cost_shift == 0.0
    assert result3.initial_stress > 1e-8
    assert result3.final_stress <= result3.initial_stress + 1e-15
    assert np.isfinite(result3.refined_coords).all()
    assert result3.objective == pytest.approx(result3.route_cost)
    assert np.array_equal(
        result3.geometry_cost_matrix, D3
    )

    # Non-PSD: the four-node cycle metric has a negative Gram eigenvalue.
    C4 = np.array(
        [[0.0, 1.0, 2.0, 1.0],
         [1.0, 0.0, 1.0, 2.0],
         [2.0, 1.0, 0.0, 1.0],
         [1.0, 2.0, 1.0, 0.0]],
        dtype=float,
    )
    instance4 = {"demands": [1.0, 1.0, 1.0], "capacity": 3.0, "num_vehicle": 1}
    result4 = solve_pipeline(
        C4, instance4, FixedRouteSolver([[0, 1, 2, 3, 0]]), max_iter=50
    )
    assert result4.mds_kind == "non_psd_positive_truncation"
    assert result4.cost_shift == 0.0
    assert result4.initial_stress > 1e-8
    assert result4.final_stress <= result4.initial_stress + 1e-15
    assert np.isfinite(result4.refined_coords).all()
    assert result4.objective == pytest.approx(result4.route_cost)
    assert result4.objective == pytest.approx(
        float(result4.cost_vector @ result4.decision_vector)
    )


def test_pipeline_shifts_negative_costs_only_for_geometry_and_reports_original_q(solver):
    coords, demands = official_instance(seed=7)
    C0 = pairwise(coords)
    C = C0 - 1.0
    np.fill_diagonal(C, 0.0)
    upper = np.triu_indices(20, k=1)
    q = C[upper]
    assert np.any(q < 0.0)

    model = vrpModel(
        20,
        demands,
        capacity=50,
        num_vehicle=10,
        backend="l2r",
        l2r_path=L2R_ROOT,
        checkpoint_path=CHECKPOINT,
    )
    result = solve_from_model(model, q, solver=solver)

    assert np.array_equal(result.cost_matrix, C)
    assert np.any(result.cost_matrix < 0.0)
    assert result.cost_shift == pytest.approx(-float(np.min(C)))
    assert result.cost_shift > 0.0
    expected_geometry = C + result.cost_shift
    np.fill_diagonal(expected_geometry, 0.0)
    assert np.allclose(result.geometry_cost_matrix, expected_geometry)
    assert np.min(result.geometry_cost_matrix) >= 0.0
    assert np.all(np.diag(result.geometry_cost_matrix) == 0.0)
    assert np.array_equal(result.cost_vector, q)
    assert result.initial_stress == pytest.approx(
        stress(result.geometry_cost_matrix, result.initial_coords)
    )
    assert result.final_stress == pytest.approx(
        stress(result.geometry_cost_matrix, result.refined_coords)
    )
    assert result.final_stress <= result.initial_stress + 1e-15
    assert result.mds_kind in {
        "exact_rank_le_2",
        "psd_rank_gt_2",
        "non_psd_positive_truncation",
    }

    x = np.asarray(model.routes_to_x(result.routes), dtype=np.float64)
    assert np.array_equal(result.decision_vector, x)
    assert set(np.unique(result.decision_vector)) <= {0.0, 1.0}
    assert_basic_cvrp_feasible(result.routes, demands, 50.0, 10, 20)
    expected_objective = float(q @ x)
    assert result.objective == pytest.approx(expected_objective)
    assert result.route_cost == pytest.approx(expected_objective)
    assert result.objective < 0.0
    proxy_cost = original_route_cost(result.geometry_cost_matrix, result.routes)
    assert not math.isclose(
        result.objective, proxy_cost, rel_tol=1e-9, abs_tol=1e-9
    )
