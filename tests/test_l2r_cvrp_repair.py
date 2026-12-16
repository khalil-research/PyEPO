"""Tests for basic PyEPO-feasibility repair of raw L2R CVRP routes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pyepo.model import vrpModel
from pyepo.model.l2r import (
    CVRPInferenceAdapter,
    CVRPRouteRepairResult,
    L2RRouteRepairError,
    L2RSolutionError,
    repair_cvrp_routes,
    solve_cvrp_from_model,
    solve_cvrp_pipeline,
    solve_pipeline,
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


def route_feasible(routes, demands, capacity, num_vehicle):
    if not 1 <= len(routes) <= num_vehicle:
        return False
    visited = []
    for route in routes:
        if route[0] != 0 or route[-1] != 0:
            return False
        customers = route[1:-1]
        if len(customers) < 2 or len(set(customers)) != len(customers):
            return False
        if sum(float(demands[node - 1]) for node in customers) > capacity + 1e-9:
            return False
        visited.extend(customers)
    return sorted(visited) == list(range(1, 1 + len(demands)))


class FixedRouteSolver:
    def __init__(self, routes):
        self.routes = routes
        self.last_coordinate_scale = None
        self.last_coordinate_offset = None

    def solve(self, coords, demands, capacity):
        return [list(route) for route in self.routes]


C5 = np.array(
    [
        [0.0, 10.0, 2.0, 4.0, 6.0],
        [10.0, 0.0, 3.0, 7.0, 9.0],
        [2.0, 3.0, 0.0, 5.0, 8.0],
        [4.0, 7.0, 5.0, 0.0, 1.0],
        [6.0, 9.0, 8.0, 1.0, 0.0],
    ]
)


def test_repair_inserts_single_customer_at_minimum_cost_delta():
    raw = [[0, 1, 0], [0, 2, 3, 4, 0]]
    raw_before = [list(route) for route in raw]
    demands = np.ones(4)
    base_route = raw[1]
    deltas = [
        C5[base_route[pos - 1], 1]
        + C5[1, base_route[pos]]
        - C5[base_route[pos - 1], base_route[pos]]
        for pos in range(1, len(base_route))
    ]

    result = repair_cvrp_routes(raw, C5, demands, 4.0, 2)

    assert isinstance(result, CVRPRouteRepairResult)
    assert result.applied is True
    assert raw == raw_before
    assert len(result.routes) == 1
    assert sorted(result.routes[0][1:-1]) == [1, 2, 3, 4]
    assert route_cost(C5, result.routes) == pytest.approx(
        route_cost(C5, [base_route]) + min(deltas)
    )
    assert route_feasible(result.routes, demands, 4.0, 2)
    assert any("inserted customer 1" in action for action in result.actions)


def test_repair_merges_excess_route_within_vehicle_limit():
    raw = [[0, 1, 2, 0], [0, 3, 4, 0]]
    demands = np.ones(4)

    result = repair_cvrp_routes(raw, C5, demands, 4.0, 1)

    assert result.applied is True
    assert len(result.routes) == 1
    assert sorted(result.routes[0][1:-1]) == [1, 2, 3, 4]
    assert route_feasible(result.routes, demands, 4.0, 1)
    assert result.actions


def test_repair_pairs_single_customer_routes_into_two_vehicle_solution():
    raw = [[0, 1, 0], [0, 2, 0], [0, 3, 0], [0, 4, 0]]
    demands = np.ones(4)

    result = repair_cvrp_routes(raw, C5, demands, 2.0, 2)

    assert result.applied is True
    assert len(result.routes) == 2
    assert all(len(route[1:-1]) == 2 for route in result.routes)
    assert route_feasible(result.routes, demands, 2.0, 2)
    assert sum("created a two-customer route" in action for action in result.actions) == 2


def test_repair_moves_customer_from_route_to_pair_with_single_customer():
    # The retained route is full, so customer 4 cannot be inserted directly.
    # Freeing customer 3 leaves a valid two-customer route and pairs with 4.
    raw = [[0, 1, 2, 3, 0], [0, 4, 0]]
    demands = np.array([2.0, 2.0, 1.0, 4.0])

    result = repair_cvrp_routes(raw, C5, demands, 5.0, 2)

    assert result.applied is True
    assert len(result.routes) == 2
    assert route_feasible(result.routes, demands, 5.0, 2)
    assert any("moved customer 3" in action for action in result.actions)
    assert any("created a two-customer route" in action for action in result.actions)


@pytest.mark.parametrize(
    ("raw", "demands", "capacity", "num_vehicle"),
    [
        (
            [[0, 1, 0], [0, 2, 0], [0, 3, 0]],
            np.full(3, 3.0),
            5.0,
            3,
        ),
        (
            [[0, 1, 2, 0], [0, 3, 4, 0]],
            np.full(4, 2.0),
            5.0,
            1,
        ),
        (
            [[0, 1, 0]],
            np.ones(1),
            10.0,
            2,
        ),
    ],
)
def test_repair_reports_explicit_heuristic_failure(
    raw, demands, capacity, num_vehicle
):
    with pytest.raises(L2RRouteRepairError, match="Heuristic CVRP route repair failed"):
        repair_cvrp_routes(raw, C5[: len(demands) + 1, : len(demands) + 1],
                           demands, capacity, num_vehicle)


@pytest.mark.parametrize(
    ("raw", "demands", "capacity", "num_vehicle"),
    [
        ([[0, 1, 2, 1, 0], [0, 3, 4, 0]], np.ones(4), 4.0, 2),
        ([[0, 1, 2, 0], [0, 3, 4, 0]], np.full(4, 2.0), 3.0, 2),
        ([[0, 1, 0]], np.ones(4), 4.0, 2),
    ],
)
def test_repair_does_not_hide_structural_errors(raw, demands, capacity, num_vehicle):
    with pytest.raises(L2RSolutionError) as excinfo:
        repair_cvrp_routes(raw, C5, demands, capacity, num_vehicle)
    assert not isinstance(excinfo.value, L2RRouteRepairError)


def test_cvrp_pipeline_repairs_single_customer_and_keeps_original_objective():
    C = C5 - 2.0
    np.fill_diagonal(C, 0.0)
    demands = np.ones(4)
    instance = {"demands": demands, "capacity": 4.0, "num_vehicle": 2}
    raw = [[0, 1, 0], [0, 2, 3, 4, 0]]

    result = solve_cvrp_pipeline(C, instance, FixedRouteSolver(raw))

    assert result.cost_transform == "cvrp_potential"
    assert result.repair_applied is True
    assert result.raw_routes == raw
    assert result.routes != raw
    assert route_feasible(result.routes, demands, 4.0, 2)
    assert result.route_cost == pytest.approx(route_cost(C, result.routes))
    assert result.objective == pytest.approx(result.route_cost)
    assert set(np.unique(result.decision_vector)) <= {0.0, 1.0}
    assert isinstance(result.inference_adapter, CVRPInferenceAdapter)
    assert np.array_equal(result.inference_adapter.original_cost_matrix, C)
    assert not np.allclose(result.geometry_cost_matrix, C)


def test_repair_can_be_disabled_and_legacy_uniform_remains_strict():
    demands = np.ones(4)
    instance = {"demands": demands, "capacity": 4.0, "num_vehicle": 2}
    raw = [[0, 1, 0], [0, 2, 3, 4, 0]]

    with pytest.raises(L2RSolutionError):
        solve_cvrp_pipeline(
            C5, instance, FixedRouteSolver(raw), repair_infeasible_routes=False
        )
    # Legacy uniform transform keeps its existing strict behaviour by default.
    with pytest.raises(L2RSolutionError):
        solve_pipeline(C5, instance, FixedRouteSolver(raw))

    repaired = solve_pipeline(
        C5, instance, FixedRouteSolver(raw), repair_infeasible_routes=True
    )
    assert repaired.cost_transform == "uniform"
    assert repaired.repair_applied is True
    assert repaired.raw_routes == raw
    assert route_feasible(repaired.routes, demands, 4.0, 2)

    with pytest.raises(ValueError, match="repair_infeasible_routes"):
        solve_pipeline(C5, instance, FixedRouteSolver(raw), repair_infeasible_routes="yes")


def test_cvrp_pipeline_surfaces_heuristic_failure_without_returning_invalid_solution():
    demands = np.full(4, 2.0)
    instance = {"demands": demands, "capacity": 5.0, "num_vehicle": 1}
    raw = [[0, 1, 2, 0], [0, 3, 4, 0]]

    with pytest.raises(L2RRouteRepairError, match="Heuristic CVRP route repair failed"):
        solve_cvrp_pipeline(C5, instance, FixedRouteSolver(raw))


@pytest.fixture(scope="module")
def real_cvrp_repair_instance():
    rng = np.random.default_rng(7)
    coords = rng.uniform(0.0, 1.0, size=(20, 2))
    demands = np.ones(19)
    cost_matrix = pairwise(coords)
    model = vrpModel(
        20,
        demands,
        capacity=5.0,
        num_vehicle=7,
        backend="l2r",
        l2r_path=L2R_ROOT,
        checkpoint_path=CHECKPOINT,
    )
    return model, demands, cost_matrix


def test_real_checkpoint_full_chain_repairs_single_customer_route(real_cvrp_repair_instance):
    model, demands, cost_matrix = real_cvrp_repair_instance
    upper = np.triu_indices(20, k=1)
    q = cost_matrix[upper]

    result = solve_cvrp_from_model(model, q)

    assert result.raw_routes is not None
    assert any(len(route) == 3 for route in result.raw_routes)
    assert result.repair_applied is True
    assert route_feasible(result.routes, demands, 5.0, 7)
    assert route_feasible(result.raw_routes, demands, 5.0, 7) is False

    model.setObj(q)
    x = model.routes_to_x(result.routes)
    assert np.array_equal(result.decision_vector, x)
    assert set(np.unique(result.decision_vector)) <= {0.0, 1.0}
    assert result.objective == pytest.approx(float(q @ x))
    assert result.route_cost == pytest.approx(route_cost(cost_matrix, result.routes))
    assert result.objective == pytest.approx(result.route_cost)
    assert np.array_equal(result.cost_matrix, cost_matrix)
    assert result.inference_adapter is not None
    assert np.array_equal(result.inference_adapter.original_cost_matrix, cost_matrix)
