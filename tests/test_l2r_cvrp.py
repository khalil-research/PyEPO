"""Correctness tests for the Lecture 12 CVRP problem foundation.

These tests cover the reference data model, reference environment and route
conversion independently of the neural solver.  Legacy TSP tests remain in
test_l2r_tsp.py and are run separately as the regression suite.
"""

from __future__ import annotations

import numpy as np
import pytest

from pyepo.model.l2r import (
    CVRPEnv,
    CVRPEnvironment,
    CVRPEnvironmentError,
    CVRPProblem,
    classical_mds,
    routes_to_edge_vector,
)


def pairwise_matrix(coords):
    coords = np.asarray(coords, dtype=float)
    delta = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(delta * delta, axis=2))


def symmetric_cost_matrix(num_nodes, seed=0):
    rng = np.random.default_rng(seed)
    upper = rng.integers(1, 20, size=num_nodes * (num_nodes - 1) // 2)
    matrix = np.zeros((num_nodes, num_nodes))
    matrix[np.triu_indices(num_nodes, k=1)] = upper
    return matrix + matrix.T


# --- Phase B: CVRPProblem --------------------------------------------------

def test_cvrp100_cost_vector_dimension_and_coordinate_shape():
    rng = np.random.default_rng(2026)
    coords = rng.uniform(0.0, 1.0, size=(101, 2))
    matrix = pairwise_matrix(coords)
    demands = rng.integers(1, 10, size=100)
    problem = CVRPProblem(100, matrix, demands, capacity=50.0, max_vehicles=10)

    assert problem.num_nodes == 101
    assert problem.customer_nodes == tuple(range(1, 101))
    assert problem.num_edges == 5050
    assert problem.cost_matrix.shape == (101, 101)
    assert problem.cost_vector().shape == (5050,)
    assert len(problem.edge_index) == 5050
    assert problem.edge_index[(0, 1)] == 0
    assert problem.edge_index[(99, 100)] == 5049
    assert classical_mds(problem.cost_matrix).shape == (101, 2)


def test_cost_matrix_reconstruction_matches_edges():
    num_customers = 5
    matrix = symmetric_cost_matrix(num_customers + 1, seed=11)
    demands = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    problem = CVRPProblem(num_customers, matrix, demands, capacity=10.0)

    q = problem.cost_vector()
    reconstructed = np.zeros_like(problem.cost_matrix)
    upper = np.triu_indices(problem.num_nodes, k=1)
    reconstructed[upper] = q
    reconstructed = reconstructed + reconstructed.T

    assert np.array_equal(reconstructed, problem.cost_matrix)
    assert q.shape == (problem.num_edges,)
    for index, (i, j) in enumerate(problem.edges):
        assert problem.edge_index[(i, j)] == index
        assert q[index] == matrix[i, j]


def test_depot_and_customer_indexing_convention():
    demands = np.array([2.0, 3.0, 4.0])
    problem = CVRPProblem(
        3,
        symmetric_cost_matrix(4, seed=3),
        demands,
        capacity=5.0,
    )
    assert problem.depot_index == 0
    assert problem.depot_demand == 0.0
    assert problem.customer_nodes == (1, 2, 3)
    assert problem.demand(0) == 0.0
    assert [problem.demand(node) for node in (1, 2, 3)] == [2.0, 3.0, 4.0]
    assert problem.demands.shape == (problem.num_customers,)

    with pytest.raises(ValueError, match="exclude the depot"):
        CVRPProblem(
            3,
            symmetric_cost_matrix(4, seed=3),
            np.array([0.0, 2.0, 3.0, 4.0]),
            capacity=5.0,
        )


def test_nonzero_depot_index_is_consistent_in_data_and_environment():
    demands = np.array([1.0, 2.0, 1.0])  # customers at nodes 0, 1, 3
    problem = CVRPProblem(
        3,
        symmetric_cost_matrix(4, seed=5),
        demands,
        capacity=3.0,
        depot_index=2,
    )
    assert problem.customer_nodes == (0, 1, 3)
    assert problem.demand(2) == 0.0
    assert [problem.demand(node) for node in (0, 1, 3)] == [1.0, 2.0, 1.0]

    env = CVRPEnv(problem)
    assert env.current_node == 2
    for node in (0, 1, 2, 3, 2):
        env.step(node)
    assert env.done()
    assert env.get_routes() == [[2, 0, 1, 2], [2, 3, 2]]


def test_general_costs_may_be_negative_but_edm_helper_refuses_to_clip():
    matrix = np.array(
        [
            [0.0, -2.0, 3.0],
            [-2.0, 0.0, -4.0],
            [3.0, -4.0, 0.0],
        ]
    )
    problem = CVRPProblem(2, matrix, [1.0, 2.0], capacity=5.0)
    assert np.array_equal(problem.cost_matrix, matrix)
    with pytest.raises(ValueError, match="negative objective costs"):
        problem.edm_distances()

    positive = np.array([[0.0, 2.0], [2.0, 0.0]])
    positive_problem = CVRPProblem(1, positive, [1.0], capacity=5.0)
    distances = positive_problem.edm_distances()
    assert np.array_equal(distances, positive)
    assert distances is not positive_problem.cost_matrix


def test_cost_matrix_validation():
    valid = symmetric_cost_matrix(3, seed=1)
    demands = [1.0, 1.0]
    bad_matrices = [
        np.zeros((3, 2)),
        np.full((3, 3), np.nan),
        np.full((3, 3), np.inf),
        np.array([[0.0, 1.0, 2.0], [3.0, 0.0, 4.0], [2.0, 4.0, 0.0]]),
        np.array([[1.0, 1.0], [1.0, 0.0]]),
        np.array([[1.0, 1.0, 2.0], [1.0, 0.0, 4.0], [2.0, 4.0, 0.0]]),
        valid.astype(complex),
    ]
    for matrix in bad_matrices:
        with pytest.raises(ValueError):
            CVRPProblem(2, matrix, demands, capacity=5.0)


def test_demands_capacity_and_limit_validation():
    matrix = symmetric_cost_matrix(3, seed=1)
    bad_arguments = [
        dict(demands=[1.0, 1.0, 1.0]),
        dict(demands=[1.0, np.nan]),
        dict(demands=[1.0, np.inf]),
        dict(demands=[-1.0, 1.0]),
        dict(demands=[1.0, 6.0]),
    ]
    for overrides in bad_arguments:
        kwargs = dict(num_customers=2, cost_matrix=matrix, capacity=5.0)
        kwargs.update(overrides)
        with pytest.raises(ValueError):
            CVRPProblem(**kwargs)

    for capacity in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            CVRPProblem(2, matrix, [1.0, 1.0], capacity=capacity)
    for max_vehicles in (0, -1, 1.5, True):
        with pytest.raises(ValueError):
            CVRPProblem(2, matrix, [1.0, 1.0], capacity=5.0, max_vehicles=max_vehicles)
    with pytest.raises(ValueError):
        CVRPProblem(0, np.zeros((1, 1)), [], capacity=5.0)
    with pytest.raises(ValueError):
        CVRPProblem(2, matrix, [1.0, 1.0], capacity=5.0, depot_index=3)


# --- Phase C: reference CVRP Environment ----------------------------------

def _small_problem(demands, capacity, max_vehicles=None):
    num_customers = len(demands)
    return CVRPProblem(
        num_customers,
        symmetric_cost_matrix(num_customers + 1, seed=7),
        np.asarray(demands, dtype=float),
        capacity=capacity,
        max_vehicles=max_vehicles,
    )


def test_capacity_mask_and_insufficient_capacity():
    env = CVRPEnv(_small_problem([4.0, 7.0, 3.0], capacity=10.0))
    assert env.feasible_nodes() == [1, 2, 3]

    env.step(1)
    assert env.remaining_capacity == pytest.approx(6.0)
    # Customer 2 needs 7 > 6 and must be masked; customer 3 is still feasible.
    assert env.feasible_nodes() == [3, 0]

    before = env.get_state()
    with pytest.raises(CVRPEnvironmentError, match="exceeds remaining capacity"):
        env.step(2)
    assert env.get_state() == before
    assert env.visited_customers == {1}


def test_return_to_depot_restores_capacity_and_closes_route():
    env = CVRPEnv(_small_problem([4.0, 7.0], capacity=10.0))
    env.step(1)
    assert env.remaining_capacity == pytest.approx(6.0)
    env.step(0)
    assert env.current_node == 0
    assert env.remaining_capacity == pytest.approx(10.0)
    assert env.completed_routes == [[0, 1, 0]]
    assert env.feasible_nodes() == [2]
    assert not env.done()

    env.step(2)
    assert env.remaining_capacity == pytest.approx(3.0)
    env.step(0)
    assert env.done()
    assert env.get_routes() == [[0, 1, 0], [0, 2, 0]]
    assert env.selected_sequence == [0, 1, 0, 2, 0]
    assert env.remaining_capacity == pytest.approx(10.0)


def test_duplicate_customer_and_consecutive_depot_are_rejected():
    env = CVRPEnv(_small_problem([2.0, 3.0], capacity=10.0))
    with pytest.raises(CVRPEnvironmentError, match="consecutive depot"):
        env.step(0)

    env.step(1)
    with pytest.raises(CVRPEnvironmentError, match="already been visited"):
        env.step(1)
    env.step(0)
    with pytest.raises(CVRPEnvironmentError, match="consecutive depot"):
        env.step(0)


def test_multi_vehicle_route_construction_and_copies():
    env = CVRPEnv(_small_problem([2.0, 3.0, 4.0, 5.0, 1.0], capacity=10.0, max_vehicles=3))
    sequence = [1, 2, 0, 3, 4, 0, 5, 0]
    for node in sequence:
        env.step(node)

    assert env.done()
    routes = env.get_routes()
    assert routes == [[0, 1, 2, 0], [0, 3, 4, 0], [0, 5, 0]]
    assert env.selected_sequence == [0, 1, 2, 0, 3, 4, 0, 5, 0]
    assert env.completed_routes == routes
    routes[0].append(99)
    assert env.get_routes() == [[0, 1, 2, 0], [0, 3, 4, 0], [0, 5, 0]]


def test_max_vehicle_limit_rejects_extra_route():
    env = CVRPEnv(_small_problem([6.0, 6.0, 6.0], capacity=10.0, max_vehicles=2))
    env.step(1)
    env.step(0)  # route 1 of 2; customer 2 and 3 remain
    env.step(2)  # remaining capacity 4, no customer fits

    assert env.feasible_nodes() == []
    before = env.get_state()
    with pytest.raises(CVRPEnvironmentError, match="max_vehicles"):
        env.step(0)
    assert env.get_state() == before
    assert not env.done()


def test_environment_illegal_actions_and_incomplete_routes():
    env = CVRPEnv(_small_problem([2.0, 3.0], capacity=10.0))
    with pytest.raises(CVRPEnvironmentError):
        env.get_routes()
    for bad_node in (-1, 3, True, 1.5):
        with pytest.raises(CVRPEnvironmentError):
            env.step(bad_node)
    assert env.get_state() == {
        "current_node": 0,
        "remaining_capacity": 10.0,
        "visited_customers": set(),
        "selected_sequence": [0],
        "completed_routes": [],
    }

    env.step(1)
    env.step(0)
    env.step(2)
    env.step(0)
    assert env.done()
    with pytest.raises(CVRPEnvironmentError, match="already complete"):
        env.step(0)


def test_environment_alias():
    assert CVRPEnvironment is CVRPEnv


# --- Phase D: route -> edge vector conversion -----------------------------

def test_single_customer_route_uses_depot_edge_twice():
    problem = _small_problem([1.0, 1.0, 1.0, 1.0], capacity=5.0)
    usage = routes_to_edge_vector([[0, 4, 0]], problem.edge_index)
    index = problem.edge_index[(0, 4)]
    assert usage[index] == 2.0
    assert usage.sum() == 2.0
    assert np.count_nonzero(usage) == 1
    assert problem.route_cost([[0, 4, 0]]) == pytest.approx(2.0 * problem.cost_matrix[0, 4])


def test_multi_route_edge_counts_preserve_multiplicity():
    problem = _small_problem([1.0, 1.0, 1.0, 1.0, 1.0], capacity=5.0)
    routes = [[0, 1, 3, 0], [0, 2, 5, 0], [0, 4, 0]]
    usage = routes_to_edge_vector(routes, problem.edge_index)

    assert usage.shape == (problem.num_edges,)
    assert usage[problem.edge_index[(0, 4)]] == 2.0
    assert usage[problem.edge_index[(0, 1)]] == 1.0
    assert usage[problem.edge_index[(1, 3)]] == 1.0
    assert usage[problem.edge_index[(0, 3)]] == 1.0
    assert usage[problem.edge_index[(1, 2)]] == 0.0
    assert usage.sum() == 8.0

    manual = sum(
        problem.cost_matrix[i, j]
        for route in routes
        for i, j in zip(route[:-1], route[1:])
    )
    assert problem.route_cost(routes) == pytest.approx(manual)
    assert float(problem.cost_vector() @ usage) == pytest.approx(manual)


def test_route_conversion_rejects_malformed_routes():
    problem = _small_problem([1.0, 1.0, 1.0, 1.0], capacity=5.0)
    edge_index = problem.edge_index
    bad_routes = [
        [],
        [[0, 1]],
        [[0, 1, 0, 2, 0]],
        [[0, 1, 2, 1, 0]],
        [[0, 1, 0], [0, 1, 2, 0]],
        [[0, 1, 0], [2, 3, 2]],
        [[0, 1, 1, 0]],
        [[0, 1, 9, 0]],
        [[0, 1.5, 0]],
    ]
    for routes in bad_routes:
        with pytest.raises(ValueError):
            routes_to_edge_vector(routes, edge_index)


def test_route_conversion_rejects_missing_edges():
    edge_index = {(0, 1): 0, (1, 2): 1}
    with pytest.raises(ValueError, match="not present"):
        routes_to_edge_vector([[0, 1, 2, 0]], edge_index)


def test_original_objective_equals_route_edge_sum_with_negative_costs():
    num_customers = 5
    matrix = symmetric_cost_matrix(num_customers + 1, seed=13)
    # Make the objective general: negative off-diagonal costs are legal here.
    matrix = matrix - 10.0
    np.fill_diagonal(matrix, 0.0)
    problem = CVRPProblem(num_customers, matrix, [1.0] * num_customers, capacity=5.0)
    routes = [[0, 1, 3, 0], [0, 2, 5, 0], [0, 4, 0]]

    usage = routes_to_edge_vector(routes, problem.edge_index)
    manual = sum(
        matrix[i, j]
        for route in routes
        for i, j in zip(route[:-1], route[1:])
    )
    assert float(problem.cost_vector() @ usage) == pytest.approx(manual)
    assert problem.route_cost(routes) == pytest.approx(manual)

    # The same routes are reachable through the reference environment.
    env = CVRPEnv(problem)
    for node in [1, 3, 0, 2, 5, 0, 4, 0]:
        env.step(node)
    assert env.get_routes() == routes
