"""Tests for the standalone L2R CVRP solver (real neural inference, no fake routes)."""

from __future__ import annotations

import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import inference
from inference import L2RSolver

CHECKPOINT = ROOT / "pretrained" / "cvrp_best.pt"


def _instance(
    seed,
    n=20,
    capacity=50.0,
    coord_range=(100.0, 200.0),
    demand_low=1,
    demand_high=9,
):
    """Deterministic custom CVRP instance: depot row 0 plus n customers."""
    rng = np.random.default_rng(seed)
    coords = rng.uniform(coord_range[0], coord_range[1], size=(n + 1, 2))
    demands = rng.integers(demand_low, demand_high + 1, size=n).astype(np.float64)
    return coords, demands, float(capacity)


def _route_customers(routes):
    return [node for route in routes for node in route[1:-1]]


def _raw_path_length(coords, routes):
    """Path length computed independently from the original (unscaled) coords."""
    total = 0.0
    for route in routes:
        for a, b in zip(route, route[1:]):
            total += float(np.linalg.norm(coords[a] - coords[b]))
    return total


@pytest.fixture(scope="module")
def solver():
    # One solver (and one checkpoint load) is shared by the whole module.
    return L2RSolver(CHECKPOINT, device="cpu")


@pytest.fixture(scope="module")
def instance_a():
    # CVRP-20, coordinates far from the origin to exercise translation+scaling.
    return _instance(seed=7, coord_range=(100.0, 200.0))


@pytest.fixture(scope="module")
def instance_b():
    return _instance(seed=2026, coord_range=(-40.0, 60.0))


@pytest.fixture(scope="module")
def instance_c():
    # Each customer demand = 40 > capacity/2, so every route must be single-customer.
    return _instance(seed=11, demand_low=40, demand_high=40)


@pytest.fixture(scope="module")
def solution_a(solver, instance_a):
    coords, demands, cap = instance_a
    routes = solver.solve(coords, demands, cap)
    offset = solver.last_coordinate_offset
    return {
        "routes": routes,
        "vehicle_count": len(routes),
        "single_customer_routes": sum(1 for route in routes if len(route) == 3),
        "l2r_normalized_distance": solver.last_normalized_distance,
        "l2r_scale": solver.last_coordinate_scale,
        "l2r_offset": None if offset is None else offset.copy(),
    }


def test_cvrp20_inference_returns_routes(instance_a, solution_a):
    coords, demands, cap = instance_a
    assert coords.shape == (21, 2)
    assert demands.shape == (20,)
    assert cap == 50.0

    routes = solution_a["routes"]
    assert isinstance(routes, list) and routes
    assert all(isinstance(route, list) for route in routes)
    assert all(isinstance(node, int) for route in routes for node in route)
    assert all(len(route) >= 3 for route in routes)

    print(
        f"\nCVRP-20 normal instance: vehicle_count={solution_a['vehicle_count']}, "
        f"single_customer_routes={solution_a['single_customer_routes']}"
    )


def test_each_customer_visited_exactly_once(solution_a):
    routes = solution_a["routes"]
    customers = _route_customers(routes)
    assert len(customers) == 20
    assert sorted(customers) == list(range(1, 21))
    assert all(count == 1 for count in Counter(customers).values())


def test_routes_start_and_end_at_depot(solution_a):
    routes = solution_a["routes"]
    for route in routes:
        assert route[0] == 0
        assert route[-1] == 0
        assert len(route) >= 3
        assert 0 not in route[1:-1]
        assert all(1 <= node <= 20 for node in route[1:-1])


def test_route_load_within_capacity(instance_a, solution_a):
    _, demands, cap = instance_a
    for route in solution_a["routes"]:
        load = sum(float(demands[node - 1]) for node in route[1:-1])
        assert load <= cap + 1e-9, (route, load, cap)


def test_route_length_from_original_coordinates(instance_a, solution_a):
    coords, _, _ = instance_a
    raw_length = _raw_path_length(coords, solution_a["routes"])
    assert math.isfinite(raw_length)
    assert raw_length > 0.0
    print(f"\nCVRP-20 raw route length (original coordinates) = {raw_length:.6f}")


def test_l2r_distance_matches_scaled_original_length(instance_a, solution_a):
    coords, _, _ = instance_a
    raw_length = _raw_path_length(coords, solution_a["routes"])
    scale = solution_a["l2r_scale"]
    offset = solution_a["l2r_offset"]
    l2r_normalized = solution_a["l2r_normalized_distance"]

    assert scale is not None and scale > 0.0
    assert offset is not None
    expected_scale = float(np.max(coords.max(axis=0) - coords.min(axis=0)))
    assert math.isclose(scale, expected_scale, rel_tol=1e-12)
    assert np.allclose(offset, coords.min(axis=0), rtol=0.0, atol=1e-12)

    assert l2r_normalized is not None and l2r_normalized > 0.0
    # L2R's geometry distance is in normalized coordinates; undo the uniform scale.
    l2r_original_units = l2r_normalized * scale
    normalized_raw = raw_length / scale

    print(
        f"\nL2R normalized distance = {l2r_normalized:.9f}; scale = {scale:.6f}; "
        f"L2R original units = {l2r_original_units:.6f}; "
        f"raw original units = {raw_length:.6f}; "
        f"relative difference = {abs(raw_length - l2r_original_units) / raw_length:.3e}"
    )
    assert math.isclose(normalized_raw, l2r_normalized, rel_tol=1e-5, abs_tol=1e-4)
    assert math.isclose(raw_length, l2r_original_units, rel_tol=1e-5, abs_tol=1e-3)


def test_same_solver_consecutively_solves_two_instances(solver, instance_a, instance_b):
    routes_a = solver.solve(*instance_a)
    # Capture A's diagnostics before the second solve overwrites solver state.
    scale_a = solver.last_coordinate_scale
    distance_a = solver.last_normalized_distance
    routes_b = solver.solve(*instance_b)
    scale_b = solver.last_coordinate_scale
    distance_b = solver.last_normalized_distance

    assert routes_a != routes_b
    assert solver.last_routes == routes_b
    assert scale_a is not None and distance_a is not None
    assert scale_b is not None and distance_b is not None
    assert solver.last_coordinate_scale == scale_b
    assert solver.last_normalized_distance == distance_b
    for (coords, demands, cap), routes, scale, distance in (
        (instance_a, routes_a, scale_a, distance_a),
        (instance_b, routes_b, scale_b, distance_b),
    ):
        customers = _route_customers(routes)
        assert len(routes) >= 1
        assert sorted(customers) == list(range(1, 21))
        for route in routes:
            assert route[0] == 0 and route[-1] == 0 and len(route) >= 3
            assert 0 not in route[1:-1]
            load = sum(float(demands[node - 1]) for node in route[1:-1])
            assert load <= cap + 1e-9
        raw_length = _raw_path_length(coords, routes)
        assert math.isfinite(raw_length) and raw_length > 0.0
        assert math.isclose(raw_length / scale, distance, rel_tol=1e-5, abs_tol=1e-4)

    print(
        f"\nFirst instance: vehicle_count={len(routes_a)}, "
        f"single_customer_routes={sum(1 for route in routes_a if len(route) == 3)}"
    )
    print(
        f"Second instance (same solver): vehicle_count={len(routes_b)}, "
        f"single_customer_routes={sum(1 for route in routes_b if len(route) == 3)}"
    )


def test_high_demand_single_customer_routes_and_vehicle_count(solver, instance_c, solution_a):
    routes = solver.solve(*instance_c)
    customers = _route_customers(routes)
    assert sorted(customers) == list(range(1, 21))
    for route in routes:
        assert route[0] == 0 and route[-1] == 0
        load = sum(float(instance_c[1][node - 1]) for node in route[1:-1])
        assert load <= instance_c[2] + 1e-9

    single_routes = [route for route in routes if len(route) == 3]
    # demands=40, capacity=50 -> no two customers fit in one vehicle.
    assert len(routes) == 20
    assert len(single_routes) == 20

    print(
        f"\nNormal CVRP-20: vehicle_count={solution_a['vehicle_count']}, "
        f"single_customer_routes={solution_a['single_customer_routes']}"
    )
    print(
        f"High-demand CVRP-20 (all demands=40, capacity=50): "
        f"vehicle_count={len(routes)}, single_customer_routes={len(single_routes)}"
    )


def test_solver_reuses_environment_across_problem_sizes(solver):
    coords, demands, cap = _instance(seed=99, n=8, coord_range=(0.0, 1.0))
    routes = solver.solve(coords, demands, cap)
    customers = _route_customers(routes)
    assert sorted(customers) == list(range(1, 9))
    for route in routes:
        assert route[0] == 0 and route[-1] == 0 and len(route) >= 3
        assert 0 not in route[1:-1]
        load = sum(float(demands[node - 1]) for node in route[1:-1])
        assert load <= cap + 1e-9


def test_input_validation_rejects_invalid_data(solver):
    coords, demands, cap = _instance(seed=3, n=4, coord_range=(0.0, 10.0))

    with pytest.raises(ValueError):
        solver.solve(np.column_stack([coords, np.zeros(len(coords))]), demands, cap)
    with pytest.raises(ValueError):
        solver.solve(coords[:1], demands[:0], cap)
    with pytest.raises(ValueError):
        solver.solve(coords, demands[:-1], cap)
    with pytest.raises(ValueError):
        solver.solve(coords, demands, 0)
    with pytest.raises(ValueError):
        solver.solve(coords, demands, -5.0)
    with pytest.raises(ValueError):
        solver.solve(coords, demands, [cap])

    negative_demands = demands.copy()
    negative_demands[0] = -1.0
    with pytest.raises(ValueError):
        solver.solve(coords, negative_demands, cap)

    oversized_demands = demands.copy()
    oversized_demands[0] = cap + 1.0
    with pytest.raises(ValueError):
        solver.solve(coords, oversized_demands, cap)

    nonfinite_coords = coords.copy()
    nonfinite_coords[0, 0] = np.nan
    with pytest.raises(ValueError):
        solver.solve(nonfinite_coords, demands, cap)

    nonfinite_demands = demands.copy()
    nonfinite_demands[0] = np.inf
    with pytest.raises(ValueError):
        solver.solve(coords, nonfinite_demands, cap)

    # The solver remains usable after validation failures.
    routes = solver.solve(coords, demands, cap)
    assert sorted(_route_customers(routes)) == [1, 2, 3, 4]


def test_model_is_loaded_only_during_initialization(solver, instance_a, monkeypatch):
    def fail_if_reloaded(*args, **kwargs):
        raise AssertionError("solve() must not reload the checkpoint")

    # Monkeypatch the torch module used by inference; solve() should not call load.
    monkeypatch.setattr(inference.torch, "load", fail_if_reloaded)
    routes = solver.solve(*instance_a)
    assert sorted(_route_customers(routes)) == list(range(1, 21))
