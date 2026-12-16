"""Basic capacity-feasible route insertion repair for PyEPO CVRP.

The native L2R CVRP environment is not restricted to PyEPO's feasible region:
it can finish a route with one customer and does not impose an upper bound on
vehicle count.  This module tries a deliberately small, deterministic repair:
single-customer routes and excess routes are dissolved into a customer pool,
then customers are inserted at minimum original-cost delta into retained
routes or, when the vehicle budget allows, paired into a new two-customer
route.

This is a heuristic repair only.  Failure means that this basic insertion
heuristic cannot produce a PyEPO-feasible route, not that the mathematical
CVRP instance is infeasible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np

from .vrp import L2RSolutionError

__all__ = [
    "CVRPRouteRepairError",
    "CVRPRouteRepairResult",
    "repair_cvrp_routes",
]


class L2RRouteRepairError(L2RSolutionError):
    """Raised when the basic greedy insertion repair cannot find a solution."""


@dataclass(frozen=True)
class CVRPRouteRepairResult:
    """Outcome of one repair attempt.

    ``routes`` is always a fresh list.  ``applied`` is True only if at least
    one route was dissolved or rebuilt; it is False when the raw L2R routes
    were already strictly PyEPO-feasible.
    """

    routes: list[list[int]]
    applied: bool
    actions: tuple[str, ...]


def _copy_routes(routes: Any) -> list[list[int]]:
    if not isinstance(routes, (list, tuple)):
        raise L2RSolutionError("L2R routes must be a list of routes.")
    copied: list[list[int]] = []
    for route_index, route in enumerate(routes):
        if not isinstance(route, (list, tuple, np.ndarray)):
            raise L2RSolutionError(
                f"Route {route_index} is not a sequence of node indices."
            )
        nodes = list(route)
        if not nodes:
            raise L2RSolutionError(f"Route {route_index} is empty.")
        for node in nodes:
            if isinstance(node, (bool, np.bool_)) or not isinstance(
                node, (Integral, np.integer)
            ):
                raise L2RSolutionError(
                    f"Route {route_index} contains a non-integer node index: {node!r}."
                )
        copied.append([int(node) for node in nodes])
    return copied


def _validate_problem(
    cost_matrix: Any,
    demands: Any,
    capacity: Any,
    num_vehicle: Any,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    matrix = np.asarray(cost_matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("cost_matrix must be a square matrix.")
    if matrix.shape[0] < 2:
        raise ValueError("cost_matrix must describe a depot and at least one customer.")
    if not np.isfinite(matrix).all():
        raise ValueError("cost_matrix must contain only finite real values.")

    demand_array = np.asarray(demands, dtype=np.float64)
    if demand_array.shape != (matrix.shape[0] - 1,):
        raise ValueError(
            f"demands must have shape ({matrix.shape[0] - 1},), "
            f"got {demand_array.shape}."
        )
    if not np.isfinite(demand_array).all() or np.any(demand_array < 0.0):
        raise ValueError("demands must be finite and non-negative.")

    if isinstance(capacity, (bool, np.bool_)):
        raise ValueError("capacity must be a finite positive scalar.")
    try:
        capacity_array = np.asarray(capacity, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("capacity must be a finite positive scalar.") from exc
    if capacity_array.ndim != 0:
        raise ValueError("capacity must be a finite positive scalar.")
    capacity_value = float(capacity_array)
    if not math.isfinite(capacity_value) or capacity_value <= 0.0:
        raise ValueError("capacity must be a finite positive scalar.")
    if np.any(demand_array > capacity_value + 1e-12):
        raise ValueError("each customer demand must not exceed capacity.")

    if isinstance(num_vehicle, (bool, np.bool_)) or not isinstance(
        num_vehicle, (Integral, np.integer)
    ):
        raise ValueError("num_vehicle must be a positive integer.")
    vehicle_value = int(num_vehicle)
    if vehicle_value <= 0:
        raise ValueError("num_vehicle must be a positive integer.")
    return matrix, demand_array, capacity_value, vehicle_value


def _validate_structure(
    routes: list[list[int]],
    num_nodes: int,
    demands: np.ndarray,
    capacity: float,
    tolerance: float,
) -> None:
    """Reject malformed, duplicated, missing, or over-capacity routes."""
    visited: list[int] = []
    for route_index, route in enumerate(routes):
        if route[0] != 0 or route[-1] != 0:
            raise L2RSolutionError(
                f"Route {route_index} must start and end at depot 0."
            )
        customers = route[1:-1]
        if not customers:
            raise L2RSolutionError(f"Route {route_index} has no customers.")
        if any(node <= 0 or node >= num_nodes for node in customers):
            raise L2RSolutionError(
                f"Route {route_index} contains an invalid customer index: {customers}."
            )
        if len(set(customers)) != len(customers):
            raise L2RSolutionError(
                f"Route {route_index} visits a customer more than once: {customers}."
            )
        load = float(sum(float(demands[node - 1]) for node in customers))
        if load > capacity + tolerance:
            raise L2RSolutionError(
                f"Route {route_index} exceeds capacity: {load:g} > {capacity:g}."
            )
        visited.extend(customers)

    if len(visited) != num_nodes - 1 or sorted(visited) != list(range(1, num_nodes)):
        raise L2RSolutionError(
            "Every customer must be visited exactly once; got "
            f"{sorted(visited)} for customers 1..{num_nodes - 1}."
        )


def _route_load(route: list[int], demands: np.ndarray) -> float:
    return float(sum(float(demands[node - 1]) for node in route[1:-1]))


def _greedy_insert(
    base_routes: list[list[int]],
    pool: list[int],
    matrix: np.ndarray,
    demands: np.ndarray,
    capacity: float,
    num_vehicle: int,
    tolerance: float,
) -> tuple[list[list[int]], list[str]] | None:
    """Try to place every pool customer; return None when the heuristic fails."""
    routes = [list(route) for route in base_routes]
    actions: list[str] = []
    # Large demands first is a small bin-packing heuristic.  Ties use node index
    # so repeated runs are deterministic.
    remaining = sorted(pool, key=lambda node: (-float(demands[node - 1]), node))

    while remaining:
        customer = remaining.pop(0)
        demand = float(demands[customer - 1])

        best_insertion: tuple[float, int, int] | None = None
        for route_index, route in enumerate(routes):
            if _route_load(route, demands) + demand > capacity + tolerance:
                continue
            for position in range(1, len(route)):
                left, right = route[position - 1], route[position]
                delta = (
                    float(matrix[left, customer])
                    + float(matrix[customer, right])
                    - float(matrix[left, right])
                )
                candidate = (delta, route_index, position)
                if best_insertion is None or candidate < best_insertion:
                    best_insertion = candidate

        if best_insertion is not None:
            _, route_index, position = best_insertion
            routes[route_index].insert(position, customer)
            actions.append(
                f"inserted customer {customer} into route {route_index + 1}"
            )
            continue

        # No retained route can accept this customer.  Start a two-customer
        # route only when the remaining vehicle budget allows it.
        if len(routes) >= num_vehicle:
            return None
        best_pair: tuple[float, int, int, bool] | None = None
        for other_index, other in enumerate(remaining):
            if demand + float(demands[other - 1]) > capacity + tolerance:
                continue
            forward = (
                float(matrix[0, customer])
                + float(matrix[customer, other])
                + float(matrix[other, 0])
            )
            backward = (
                float(matrix[0, other])
                + float(matrix[other, customer])
                + float(matrix[customer, 0])
            )
            if forward <= backward:
                candidate = (forward, other_index, other, True)
            else:
                candidate = (backward, other_index, other, False)
            if best_pair is None or candidate < best_pair:
                best_pair = candidate

        if best_pair is not None:
            _, other_index, other, forward = best_pair
            remaining.pop(other_index)
            if forward:
                routes.append([0, customer, other, 0])
                actions.append(
                    f"created a two-customer route [{customer}, {other}]"
                )
            else:
                routes.append([0, other, customer, 0])
                actions.append(
                    f"created a two-customer route [{other}, {customer}]"
                )
            continue

        # Last resort before giving up: free one customer from a route that
        # still keeps at least two customers, then pair it with the unplaceable
        # customer in a new route. This handles nearly-full retained routes
        # without dissolving the entire solution or exceeding the vehicle cap.
        best_assisted: tuple[float, int, int, int, bool] | None = None
        if len(routes) < num_vehicle:
            for route_index, route in enumerate(routes):
                if len(route) < 5:
                    continue
                for position in range(1, len(route) - 1):
                    other = route[position]
                    if demand + float(demands[other - 1]) > capacity + tolerance:
                        continue
                    left, right = route[position - 1], route[position + 1]
                    removal_delta = (
                        float(matrix[left, right])
                        - float(matrix[left, other])
                        - float(matrix[other, right])
                    )
                    forward_cost = (
                        float(matrix[0, customer])
                        + float(matrix[customer, other])
                        + float(matrix[other, 0])
                    )
                    backward_cost = (
                        float(matrix[0, other])
                        + float(matrix[other, customer])
                        + float(matrix[customer, 0])
                    )
                    if forward_cost <= backward_cost:
                        delta = removal_delta + forward_cost
                        candidate = (
                            delta, route_index, position, other, True
                        )
                    else:
                        delta = removal_delta + backward_cost
                        candidate = (
                            delta, route_index, position, other, False
                        )
                    if best_assisted is None or candidate < best_assisted:
                        best_assisted = candidate
        if best_assisted is None:
            return None
        _, route_index, position, other, forward = best_assisted
        routes[route_index].pop(position)
        if forward:
            routes.append([0, customer, other, 0])
            actions.append(
                f"moved customer {other} from route {route_index + 1} and "
                f"created a two-customer route [{customer}, {other}]"
            )
        else:
            routes.append([0, other, customer, 0])
            actions.append(
                f"moved customer {other} from route {route_index + 1} and "
                f"created a two-customer route [{other}, {customer}]"
            )

    return routes, actions


def _strictly_feasible(
    routes: list[list[int]],
    num_nodes: int,
    demands: np.ndarray,
    capacity: float,
    num_vehicle: int,
    tolerance: float,
) -> bool:
    if len(routes) > num_vehicle:
        return False
    visited: list[int] = []
    for route in routes:
        if len(route) < 4 or route[0] != 0 or route[-1] != 0:
            return False
        customers = route[1:-1]
        if not customers or any(node <= 0 or node >= num_nodes for node in customers):
            return False
        if len(set(customers)) != len(customers):
            return False
        if _route_load(route, demands) > capacity + tolerance:
            return False
        visited.extend(customers)
    return sorted(visited) == list(range(1, num_nodes))


def repair_cvrp_routes(
    routes: Any,
    cost_matrix: Any,
    demands: Any,
    capacity: Any,
    num_vehicle: Any,
    *,
    tolerance: float = 1e-9,
) -> CVRPRouteRepairResult:
    """Try to make raw L2R CVRP routes satisfy PyEPO feasibility.

    Malformed routes, duplicate/missing customers, and already-over-capacity
    routes raise :class:`L2RSolutionError`; they are not repaired here.
    Single-customer routes and routes beyond ``num_vehicle`` are dissolved
    into a pool and rebuilt by capacity-feasible insertion at minimum
    original-cost delta.  If the greedy attempts fail, a
    :class:`L2RRouteRepairError` is raised explicitly (never a claim that the
    original CVRP instance has no feasible solution).
    """
    matrix, demand_array, capacity_value, vehicle_value = _validate_problem(
        cost_matrix, demands, capacity, num_vehicle
    )
    if not math.isfinite(float(tolerance)) or float(tolerance) < 0.0:
        raise ValueError("tolerance must be a finite non-negative number.")
    tolerance = float(tolerance)

    clean = _copy_routes(routes)
    num_nodes = int(matrix.shape[0])
    _validate_structure(
        clean, num_nodes, demand_array, capacity_value, tolerance
    )

    has_singletons = any(len(route) == 3 for route in clean)
    if len(clean) <= vehicle_value and not has_singletons:
        return CVRPRouteRepairResult(
            routes=[list(route) for route in clean],
            applied=False,
            actions=(),
        )

    # Retain multi-customer routes (largest first when the vehicle budget is
    # smaller than their count).  Everything else goes into the customer pool.
    multi_routes = [route for route in clean if len(route) > 3]
    ordered_multi = sorted(
        enumerate(multi_routes), key=lambda item: (-(len(item[1]) - 2), item[0])
    )
    base_limit = min(len(ordered_multi), vehicle_value)

    failure_detail = (
        "capacity-feasible insertion could not place every customer within "
        f"the {vehicle_value}-vehicle limit"
    )

    # Try retaining 0..base_limit routes.  Lower retention dissolves additional
    # multi-customer routes into the pool and gives the greedy insertion more
    # freedom (at the same total vehicle budget).
    for keep_count in range(base_limit, -1, -1):
        retained_indices = {
            index for index, _ in ordered_multi[:keep_count]
        }
        base_routes = [
            list(route)
            for index, route in enumerate(multi_routes)
            if index in retained_indices
        ]
        pool: list[int] = []
        for route_index, route in enumerate(clean):
            if len(route) == 3:
                pool.extend(route[1:-1])
            else:
                # Find the multi_routes index for this clean route.
                multi_position = sum(
                    1 for earlier in clean[:route_index] if len(earlier) > 3
                )
                if multi_position not in retained_indices:
                    pool.extend(route[1:-1])

        attempt = _greedy_insert(
            base_routes,
            pool,
            matrix,
            demand_array,
            capacity_value,
            vehicle_value,
            tolerance,
        )
        if attempt is None:
            continue
        repaired, actions = attempt
        if not _strictly_feasible(
            repaired,
            num_nodes,
            demand_array,
            capacity_value,
            vehicle_value,
            tolerance,
        ):
            continue
        if keep_count < base_limit:
            actions.insert(
                0,
                f"retained {keep_count} multi-customer route(s) and rebuilt the rest",
            )
        return CVRPRouteRepairResult(
            routes=repaired,
            applied=True,
            actions=tuple(actions),
        )

    raise L2RRouteRepairError(
        "Heuristic CVRP route repair failed: " + failure_detail + "."
    )
