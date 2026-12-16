"""CVRP cost inversion, potential shift, and inference-adapter tests.

This is the Lecture 14 follow-up: a minimal CVRP cost-inversion / inference
closure.  Cost ranking is checked on the original matrix; the shifted matrix
is a geometry proxy only.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pyepo.model import vrpModel
from pyepo.model.l2r import (
    CVRPCostInversion,
    CVRPInferenceAdapter,
    L2RGeometryError,
    L2RSolutionError,
    invert_cvrp_costs,
    local_true_cost_submatrix,
    potential_shift_cvrp_costs,
    solve_cvrp_from_model,
    solve_cvrp_pipeline,
    solve_pipeline,
    true_cost_row,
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


def route_cost(matrix, routes):
    return sum(
        float(matrix[i, j])
        for route in routes
        for i, j in zip(route[:-1], route[1:])
    )


def node_potential_shifted(matrix, shift):
    num_nodes = matrix.shape[0]
    potential = np.full(num_nodes, float(shift), dtype=np.float64)
    potential[0] = 0.0
    shifted = np.asarray(matrix, dtype=np.float64) + potential[:, None] + potential[None, :]
    np.fill_diagonal(shifted, 0.0)
    return shifted


class FixedRouteSolver:
    def __init__(self, routes):
        self.routes = routes
        self.last_coordinate_scale = None
        self.last_coordinate_offset = None

    def solve(self, coords, demands, capacity):
        return [list(route) for route in self.routes]


class DummySolver:
    def __init__(self):
        self.last_selected_sequence = None
        self.last_normalized_distance = None
        self.last_coordinate_scale = None
        self.last_coordinate_offset = None
        self.calls = []

    def solve(self, coords, demands, capacity):
        self.calls.append((np.asarray(coords).copy(), np.asarray(demands).copy(), capacity))
        self.last_selected_sequence = [0, 1, 2, 0]
        self.last_normalized_distance = 1.25
        self.last_coordinate_scale = 2.0
        self.last_coordinate_offset = np.array([0.5, -0.5])
        return [[0, 1, 2, 0]]


@pytest.fixture(scope="module")
def real_cvrp_instance():
    rng = np.random.default_rng(7)
    coords = rng.uniform(0.0, 1.0, size=(20, 2))
    demands = rng.integers(1, 10, size=19)
    C0 = pairwise(coords)
    C = C0 - 1.0
    np.fill_diagonal(C, 0.0)
    model = vrpModel(
        20,
        demands,
        capacity=50,
        num_vehicle=10,
        backend="l2r",
        l2r_path=L2R_ROOT,
        checkpoint_path=CHECKPOINT,
    )
    return model, demands, C, model._get_solver()


# --- Cost inversion -------------------------------------------------------


def test_exact_euclidean_costs_are_recovered_without_stress():
    coords = np.array(
        [
            [0.0, 0.0],
            [2.0, 1.0],
            [-1.0, 3.0],
            [4.0, -2.0],
            [0.5, 0.5],
            [1.5, 2.5],
        ],
        dtype=float,
    )
    C = pairwise(coords)
    C_before = C.copy()

    result = invert_cvrp_costs(C)

    assert isinstance(result, CVRPCostInversion)
    assert np.array_equal(C, C_before)
    assert np.array_equal(result.original_cost_matrix, C)
    assert result.potential_shift == 0.0
    assert result.objective_offset == 0.0
    assert result.shift == 0.0
    assert np.allclose(result.geometry_cost_matrix, C)
    assert result.mds_kind == "exact_rank_le_2"
    assert result.coords.shape == (6, 2)
    assert np.isfinite(result.coords).all()
    assert np.allclose(pairwise(result.coords), C, atol=1e-8)
    assert result.initial_stress <= 1e-10
    assert result.stress_skipped is True


def test_non_euclidean_costs_use_mds_and_stress_without_raising():
    C4 = np.array(
        [
            [0.0, 1.0, 2.0, 1.0],
            [1.0, 0.0, 1.0, 2.0],
            [2.0, 1.0, 0.0, 1.0],
            [1.0, 2.0, 1.0, 0.0],
        ]
    )
    result = invert_cvrp_costs(C4, max_iter=100)
    assert result.mds_kind == "non_psd_positive_truncation"
    assert result.potential_shift == 0.0
    assert result.coords.shape == (4, 2)
    assert np.isfinite(result.coords).all()
    assert result.final_stress <= result.initial_stress + 1e-15
    assert result.stress_skipped is False

    rng = np.random.default_rng(11)
    D3 = pairwise(rng.normal(size=(6, 3)))
    result3 = invert_cvrp_costs(D3, max_iter=100)
    assert result3.mds_kind == "psd_rank_gt_2"
    assert result3.coords.shape == (6, 2)
    assert np.isfinite(result3.coords).all()
    assert result3.final_stress <= result3.initial_stress + 1e-15


def test_potential_shift_is_minimal_and_only_touches_off_diagonal_edges():
    # Depot edges are the binding negative costs: a = 2.
    C_depot = np.array(
        [
            [0.0, -2.0, 1.0, 3.0],
            [-2.0, 0.0, 4.0, 5.0],
            [1.0, 4.0, 0.0, 6.0],
            [3.0, 5.0, 6.0, 0.0],
        ],
        dtype=float,
    )
    shifted, a = potential_shift_cvrp_costs(C_depot)
    assert a == pytest.approx(2.0)
    assert np.allclose(shifted, node_potential_shifted(C_depot, a))
    assert shifted[0, 1] - C_depot[0, 1] == pytest.approx(a)
    assert shifted[1, 0] - C_depot[1, 0] == pytest.approx(a)
    assert shifted[1, 2] - C_depot[1, 2] == pytest.approx(2.0 * a)
    assert np.all(np.diag(shifted) == 0.0)
    assert np.all(shifted >= 0.0)
    assert C_depot[0, 1] == -2.0

    # Customer-customer edges are binding: a = -min(customer edge) / 2.
    C_customer = np.array(
        [
            [0.0, 10.0, 11.0, 12.0],
            [10.0, 0.0, -7.0, 4.0],
            [11.0, -7.0, 0.0, 3.0],
            [12.0, 4.0, 3.0, 0.0],
        ],
        dtype=float,
    )
    shifted2, a2 = potential_shift_cvrp_costs(C_customer)
    assert a2 == pytest.approx(3.5)
    assert np.allclose(shifted2, node_potential_shifted(C_customer, a2))
    assert shifted2[0, 1] - C_customer[0, 1] == pytest.approx(a2)
    assert shifted2[1, 2] - C_customer[1, 2] == pytest.approx(2.0 * a2)
    assert np.all(shifted2 >= 0.0)
    assert np.all(np.diag(shifted2) == 0.0)

    # No negative entry: no shift is needed.
    nonnegative = np.array(
        [[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]]
    )
    shifted3, a3 = potential_shift_cvrp_costs(nonnegative)
    assert a3 == 0.0
    assert np.array_equal(shifted3, nonnegative)


def test_potential_shift_preserves_ranking_of_legal_cvrp_solutions():
    C = np.array(
        [
            [0.0, -3.0, 2.0, -1.0, 4.0],
            [-3.0, 0.0, -2.0, 5.0, 1.0],
            [2.0, -2.0, 0.0, -4.0, 3.0],
            [-1.0, 5.0, -4.0, 0.0, -2.0],
            [4.0, 1.0, 3.0, -2.0, 0.0],
        ],
        dtype=float,
    )
    shifted, a = potential_shift_cvrp_costs(C)
    offset = 2.0 * (C.shape[0] - 1) * a
    # All are legal CVRP solutions with 4 customers and no single-customer
    # route; they use either one or two vehicles.
    solutions = [
        [[0, 1, 2, 0], [0, 3, 4, 0]],
        [[0, 1, 3, 0], [0, 2, 4, 0]],
        [[0, 1, 4, 0], [0, 2, 3, 0]],
        [[0, 1, 2, 3, 4, 0]],
    ]
    original_costs = np.array([route_cost(C, routes) for routes in solutions])
    geometry_costs = np.array([route_cost(shifted, routes) for routes in solutions])
    assert np.allclose(geometry_costs - original_costs, offset)
    assert np.array_equal(np.argsort(original_costs), np.argsort(geometry_costs))

    inversion = invert_cvrp_costs(C, max_iter=100)
    assert inversion.original_cost_matrix is not C
    assert np.array_equal(inversion.original_cost_matrix, C)
    assert inversion.potential_shift == pytest.approx(a)
    assert inversion.objective_offset == pytest.approx(offset)
    assert np.allclose(inversion.geometry_cost_matrix, shifted)
    assert inversion.final_stress <= inversion.initial_stress + 1e-15
    assert np.isfinite(inversion.coords).all()


# --- Pipeline and adapter --------------------------------------------------


def test_solve_cvrp_pipeline_uses_potential_shift_and_original_objective():
    C = np.array(
        [
            [0.0, -1.0, 2.0, 0.5, 1.0],
            [-1.0, 0.0, 3.0, -0.5, 1.5],
            [2.0, 3.0, 0.0, 1.0, 2.5],
            [0.5, -0.5, 1.0, 0.0, 2.0],
            [1.0, 1.5, 2.5, 2.0, 0.0],
        ],
        dtype=float,
    )
    instance = {
        "demands": np.array([1.0, 1.0, 1.0, 1.0]),
        "capacity": 4.0,
        "num_vehicle": 2,
    }
    routes = [[0, 1, 2, 0], [0, 3, 4, 0]]
    solver = FixedRouteSolver(routes)

    result = solve_cvrp_pipeline(C, instance, solver)

    a = result.cost_shift
    expected_shifted = node_potential_shifted(C, a)
    upper = np.triu_indices(5, k=1)
    expected_cost = C[upper]
    expected_decision = np.array(
        [1.0 if (i, j) in {(0, 1), (1, 2), (0, 2), (0, 3), (3, 4), (0, 4)} else 0.0
         for i, j in zip(upper[0], upper[1])]
    )
    assert np.array_equal(result.cost_matrix, C)
    assert result.cost_transform == "cvrp_potential"
    assert np.allclose(result.geometry_cost_matrix, expected_shifted)
    assert result.cost_shift > 0.0
    assert np.all(result.geometry_cost_matrix >= 0.0)
    assert np.all(np.diag(result.geometry_cost_matrix) == 0.0)
    assert result.routes == routes
    assert np.array_equal(result.cost_vector, expected_cost)
    assert np.array_equal(result.decision_vector, expected_decision)
    assert result.objective == pytest.approx(float(expected_cost @ expected_decision))
    assert result.route_cost == pytest.approx(result.objective)
    assert isinstance(result.inference_adapter, CVRPInferenceAdapter)
    assert np.array_equal(result.inference_adapter.original_cost_matrix, C)
    assert route_cost(expected_shifted, routes) - route_cost(C, routes) == pytest.approx(
        2.0 * 4 * a
    )
    # The adapter exposes the retained original cost row/submatrix as well.
    assert np.array_equal(
        result.inference_adapter.true_cost_row(0, [1, 2, 3]),
        C[0, [1, 2, 3]],
    )
    local = result.inference_adapter.local_true_cost_submatrix(1, [2, 3])
    assert local.shape == (4, 4)
    assert np.allclose(local, C[np.ix_([0, 1, 2, 3], [0, 1, 2, 3])])

    legacy = solve_pipeline(C, instance, FixedRouteSolver(routes))
    assert legacy.cost_transform == "uniform"
    assert legacy.inference_adapter is None
    assert legacy.cost_shift == pytest.approx(-float(np.min(C)))
    assert np.allclose(
        legacy.geometry_cost_matrix,
        node_potential_shifted(C, 0.0) + np.where(
            np.eye(5, dtype=bool), 0.0, legacy.cost_shift
        ),
    )

    with pytest.raises(ValueError, match="cost_transform"):
        solve_pipeline(
            C, instance, FixedRouteSolver(routes), cost_transform="no_such_transform"
        )


@pytest.mark.parametrize(
    ("demands", "capacity", "num_vehicle", "routes"),
    [
        (
            np.ones(4),
            4.0,
            2,
            [[0, 1, 0], [0, 2, 3, 4, 0]],
        ),
        (
            np.ones(4),
            4.0,
            2,
            [[0, 1, 2, 1, 0], [0, 3, 4, 0]],
        ),
        (
            np.full(4, 2.0),
            3.0,
            2,
            [[0, 1, 2, 0], [0, 3, 4, 0]],
        ),
        (
            np.ones(4),
            4.0,
            1,
            [[0, 1, 2, 0], [0, 3, 4, 0]],
        ),
    ],
)
def test_pipeline_rejects_pyepo_infeasible_routes(demands, capacity, num_vehicle, routes):
    C = np.ones((5, 5), dtype=float) - 0.5
    np.fill_diagonal(C, 0.0)
    instance = {
        "demands": demands,
        "capacity": capacity,
        "num_vehicle": num_vehicle,
    }
    with pytest.raises(L2RSolutionError):
        solve_cvrp_pipeline(C, instance, FixedRouteSolver(routes))


def test_true_cost_row_and_local_submatrix_preserve_negative_costs_and_masks():
    C = np.array(
        [
            [0.0, -2.0, 3.0, 4.0, 5.0],
            [-2.0, 0.0, 6.0, -1.0, 2.0],
            [3.0, 6.0, 0.0, 2.0, -3.0],
            [4.0, -1.0, 2.0, 0.0, 7.0],
            [5.0, 2.0, -3.0, 7.0, 0.0],
        ],
        dtype=float,
    )
    C_before = C.copy()

    row = true_cost_row(C, 1, [0, 2, 99, 3], mask=np.array([True, False, False, True]))
    assert np.allclose(row, np.array([-2.0, np.nan, np.nan, -1.0]), equal_nan=True)
    assert np.array_equal(C, C_before)

    submatrix = local_true_cost_submatrix(
        C,
        1,
        [2, 99, 4],
        mask=np.array([True, False, True]),
    )
    expected = np.array([[0.0, -2.0, 3.0, np.nan, 5.0],
                         [-2.0, 0.0, 6.0, np.nan, 2.0],
                         [3.0, 6.0, 0.0, np.nan, -3.0],
                         [np.nan, np.nan, np.nan, np.nan, np.nan],
                         [5.0, 2.0, -3.0, np.nan, 0.0]])
    assert submatrix.shape == (5, 5)
    assert np.allclose(submatrix, expected, equal_nan=True)

    with pytest.raises(ValueError, match="square"):
        true_cost_row(C[:-1], 0, [1])
    with pytest.raises(ValueError, match="finite"):
        bad = C.copy()
        bad[0, 1] = np.nan
        true_cost_row(bad, 0, [1])
    with pytest.raises(ValueError, match="number of elements"):
        true_cost_row(C, 0, [1, 2], mask=[True])
    with pytest.raises(ValueError, match="integer node ind"):
        true_cost_row(C, 0, [True])
    with pytest.raises(ValueError, match="current_node"):
        true_cost_row(C, 5, [1])


def test_inference_adapter_retains_costs_delegates_and_records_diagnostics():
    C = np.array(
        [
            [0.0, -2.0, 3.0],
            [-2.0, 0.0, -1.0],
            [3.0, -1.0, 0.0],
        ],
        dtype=float,
    )
    dummy = DummySolver()
    adapter = CVRPInferenceAdapter(dummy, original_cost_matrix=C)

    retained = adapter.original_cost_matrix
    assert retained is not None
    assert np.array_equal(retained, C)
    retained[0, 1] = 123.0
    assert adapter.original_cost_matrix[0, 1] == -2.0

    coords = np.zeros((3, 2))
    routes = adapter.solve(coords, np.ones(2), 2.0)
    assert routes == [[0, 1, 2, 0]]
    assert adapter.last_routes == routes
    assert adapter.last_routes is not routes
    assert adapter.last_selected_sequence == [0, 1, 2, 0]
    assert adapter.last_normalized_distance == 1.25
    assert adapter.last_coordinate_scale == 2.0
    assert np.array_equal(adapter.last_coordinate_offset, [0.5, -0.5])
    assert len(dummy.calls) == 1
    assert np.array_equal(adapter.true_cost_row(0, [1, 2]), [-2.0, 3.0])
    assert np.allclose(
        adapter.local_true_cost_submatrix(1, [2]),
        C[np.ix_([0, 1, 2], [0, 1, 2])],
    )

    with pytest.raises(ValueError, match="shape"):
        adapter.solve(np.zeros((2, 2)), np.ones(2), 2.0)
    with pytest.raises(L2RGeometryError):
        adapter.set_original_cost_matrix(np.array([[0.0, 1.0], [2.0, 0.0]]))
    with pytest.raises(L2RGeometryError):
        adapter.set_original_cost_matrix(np.array([[1.0, 1.0], [1.0, 0.0]]))
    with pytest.raises(L2RGeometryError):
        adapter.set_original_cost_matrix(np.array([[0.0, np.inf], [np.inf, 0.0]]))

    bare = CVRPInferenceAdapter(DummySolver())
    with pytest.raises(RuntimeError, match="No original cost matrix"):
        bare.true_cost_row(0, [1])
    bare.solve(np.zeros((2, 2)), np.ones(1), 1.0)
    assert bare.original_cost_matrix is None


# --- Real checkpoint closure ----------------------------------------------


def test_real_cvrp_checkpoint_closure_uses_original_objective(real_cvrp_instance):
    model, demands, C, solver = real_cvrp_instance
    assert np.any(C < 0.0)
    upper = np.triu_indices(20, k=1)
    q = C[upper]

    result = solve_cvrp_from_model(model, q, solver=solver)

    assert np.array_equal(result.cost_matrix, C)
    assert result.cost_transform == "cvrp_potential"
    assert result.cost_shift > 0.0
    assert np.all(result.geometry_cost_matrix >= 0.0)
    assert np.all(np.diag(result.geometry_cost_matrix) == 0.0)
    assert result.inference_adapter is not None
    assert np.array_equal(result.inference_adapter.original_cost_matrix, C)
    assert result.mds_kind in {
        "exact_rank_le_2",
        "psd_rank_gt_2",
        "non_psd_positive_truncation",
    }
    assert result.final_stress <= result.initial_stress + 1e-15
    assert np.isfinite(result.refined_coords).all()
    assert result.refined_coords.shape == (20, 2)

    model.setObj(q)
    x = model.routes_to_x(result.routes)
    assert np.array_equal(result.decision_vector, x)
    assert set(np.unique(result.decision_vector)) <= {0.0, 1.0}
    assert result.objective == pytest.approx(float(q @ x))
    assert result.route_cost == pytest.approx(result.objective)
    assert result.objective < 0.0  # genuinely priced on the original negative costs
    assert not math.isclose(
        result.objective,
        route_cost(result.geometry_cost_matrix, result.routes),
        rel_tol=1e-9,
        abs_tol=1e-9,
    )

    # Independent feasibility check (PyEPO forbids single-customer routes).
    assert 1 <= len(result.routes) <= 10
    visited = []
    for route in result.routes:
        assert route[0] == 0 and route[-1] == 0
        customers = route[1:-1]
        assert len(customers) >= 2
        assert len(set(customers)) == len(customers)
        assert sum(float(demands[node - 1]) for node in customers) <= 50.0 + 1e-9
        visited.extend(customers)
    assert sorted(visited) == list(range(1, 20))
