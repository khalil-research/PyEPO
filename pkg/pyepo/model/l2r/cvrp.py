"""Reference CVRP problem data, environment and route conversion.

This module is deliberately independent of the official L2R ``CVRPEnv`` and of
the PyEPO backend formulations.  It captures the CVRP conventions used by the
integration in a small, testable place:

* customer demands exclude the depot and are ordered by ascending customer
  node index;
* the depot has demand zero;
* ``cost_matrix`` holds *general objective costs* and is never clipped to be a
  metric.  It may contain negative off-diagonal costs.  EDM/MDS preparation
  needs distances and must ask for :meth:`CVRPProblem.edm_distances` explicitly;
* routes are lists of node indices that start and end at the depot.

The reference :class:`CVRPEnv` is for understanding and validating routes, not
a replacement for the official L2R environment.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations
from numbers import Integral, Real
from typing import Any, Optional

import numpy as np

__all__ = [
    "CVRPEnv",
    "CVRPEnvironment",
    "CVRPEnvironmentError",
    "CVRPProblem",
    "routes_to_edge_vector",
]

_EPS = 1e-9
_COST_TOL = 1e-9


def _positive_int(value: Any, name: str, minimum: int = 1) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer greater than or equal to {minimum}.")
    return int(value)


def _finite_positive(value: Any, name: str) -> float:
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real number.")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite positive scalar.")
    return result


def _real_array(value: Any, name: str, ndim: int) -> np.ndarray:
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a NumPy-compatible array.") from exc
    if array.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-dimensional array.")
    if (
        not np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.complexfloating)
    ):
        raise ValueError(f"{name} must contain real numbers.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values.")
    return np.array(array, dtype=np.float64, copy=True)


@dataclass
class CVRPProblem:
    """A small, explicit CVRP instance.

    Attributes:
        num_customers: Number of customers ``N`` (the depot is not counted).
        cost_matrix: General symmetric cost matrix of shape ``(N+1, N+1)``.
            Off-diagonal costs may be negative; they are objective costs, not
            clipped distances.
        demands: Per-customer demands of shape ``(N,)`` in ascending customer
            node-index order.  The depot demand is implicitly zero.
        capacity: Vehicle capacity, strictly positive.
        depot_index: Index of the depot in ``0 .. N``.  Defaults to 0.  The
            PyEPO/L2R adapters currently assume depot 0; this reference model
            keeps the depot index explicit so the convention is testable.
        max_vehicles: Optional positive bound on the number of routes.
    """

    num_customers: int
    cost_matrix: np.ndarray
    demands: np.ndarray
    capacity: float
    depot_index: int = 0
    max_vehicles: Optional[int] = None

    def __post_init__(self) -> None:
        customers = _positive_int(self.num_customers, "num_customers")
        total_nodes = customers + 1

        depot_index = _positive_int(self.depot_index, "depot_index", minimum=0)
        if depot_index >= total_nodes:
            raise ValueError(
                f"depot_index must be in [0, {total_nodes - 1}], got {depot_index}."
            )
        capacity = _finite_positive(self.capacity, "capacity")

        matrix = _real_array(self.cost_matrix, "cost_matrix", 2)
        if matrix.shape != (total_nodes, total_nodes):
            raise ValueError(
                f"cost_matrix must have shape ({total_nodes}, {total_nodes}), "
                f"got {matrix.shape}."
            )
        scale = max(1.0, float(np.max(np.abs(matrix))))
        tolerance = _COST_TOL * scale
        if np.max(np.abs(matrix - matrix.T)) > tolerance:
            raise ValueError("cost_matrix must be symmetric.")
        if np.max(np.abs(np.diag(matrix))) > tolerance:
            raise ValueError("cost_matrix diagonal (self-loop costs) must be zero.")
        # Only remove tiny floating-point asymmetry/diagonal noise.  Negative
        # off-diagonal costs are preserved verbatim; they are not clipped.
        matrix = 0.5 * (matrix + matrix.T)
        np.fill_diagonal(matrix, 0.0)

        demand_array = _real_array(self.demands, "demands", 1)
        if demand_array.shape != (customers,):
            raise ValueError(
                f"demands must have shape ({customers},) and exclude the depot, "
                f"got {demand_array.shape}."
            )
        if np.any(demand_array < 0.0):
            raise ValueError("demands must be nonnegative.")
        if np.any(demand_array > capacity + _EPS):
            raise ValueError("each customer demand must not exceed vehicle capacity.")

        max_vehicles = self.max_vehicles
        if max_vehicles is not None:
            max_vehicles = _positive_int(max_vehicles, "max_vehicles")

        self.num_customers = customers
        self.cost_matrix = matrix
        self.demands = demand_array
        self.capacity = capacity
        self.depot_index = depot_index
        self.max_vehicles = max_vehicles

    @property
    def num_nodes(self) -> int:
        """Total number of nodes, including the depot."""
        return self.num_customers + 1

    @property
    def num_edges(self) -> int:
        """Number of undirected edges in the symmetric complete graph."""
        return self.num_nodes * (self.num_nodes - 1) // 2

    @property
    def depot_demand(self) -> float:
        """The depot demand is always zero under the excluding-depot convention."""
        return 0.0

    @property
    def customer_nodes(self) -> tuple[int, ...]:
        """Customer node indices in ascending order (excluding the depot)."""
        return tuple(node for node in range(self.num_nodes) if node != self.depot_index)

    @property
    def edges(self) -> list[tuple[int, int]]:
        """Undirected edges in PyEPO upper-triangle order ``i < j``."""
        return list(combinations(range(self.num_nodes), 2))

    @property
    def edge_index(self) -> dict[tuple[int, int], int]:
        """Mapping from ``(i, j)`` with ``i < j`` to the cost-vector index."""
        return {edge: index for index, edge in enumerate(self.edges)}

    def demand(self, node: int) -> float:
        """Return one node's demand; the depot always has demand zero."""
        node = _positive_int(node, "node", minimum=0)
        if node >= self.num_nodes:
            raise ValueError(f"node must be in [0, {self.num_nodes - 1}], got {node}.")
        if node == self.depot_index:
            return self.depot_demand
        customers = self.customer_nodes
        return float(self.demands[customers.index(node)])

    def cost_vector(self) -> np.ndarray:
        """Return the upper-triangle edge-cost vector, aligned with ``edges``."""
        upper = np.triu_indices(self.num_nodes, k=1)
        return self.cost_matrix[upper].copy()

    def edm_distances(self) -> np.ndarray:
        """Return the matrix only when it is usable as nonnegative distances.

        Nonnegative symmetric distances are still not necessarily Euclidean;
        EDM/MDS code performs the actual representability checks.  General
        objective costs are never clipped here: negative costs raise instead.
        """
        if np.any(self.cost_matrix < 0.0):
            raise ValueError(
                "cost_matrix contains negative objective costs; EDM/MDS requires "
                "nonnegative distances. The matrix is not clipped."
            )
        return self.cost_matrix.copy()

    def routes_to_edge_vector(self, routes: Any) -> np.ndarray:
        """Convert routes to an edge-usage vector using this problem's edges."""
        return routes_to_edge_vector(routes, self.edge_index)

    def route_cost(self, routes: Any) -> float:
        """Price routes on the original cost matrix, preserving multiplicity."""
        usage = self.routes_to_edge_vector(routes)
        return float(np.dot(usage, self.cost_vector()))


class CVRPEnvironmentError(RuntimeError):
    """Raised for an illegal action or for reading an incomplete route set."""


def _validate_edge_index(edge_index: Mapping) -> tuple[dict[tuple[int, int], int], int]:
    if not isinstance(edge_index, Mapping) or not edge_index:
        raise ValueError("edge_index must be a non-empty mapping from (i, j) to index.")
    lookup: dict[tuple[int, int], int] = {}
    indices: list[int] = []
    for key, value in edge_index.items():
        if not isinstance(key, tuple) or len(key) != 2:
            raise ValueError("each edge_index key must be a pair (i, j).")
        u = _positive_int(key[0], "edge node", minimum=0)
        v = _positive_int(key[1], "edge node", minimum=0)
        index = _positive_int(value, "edge index", minimum=0)
        if u == v:
            raise ValueError("edge_index must not contain self-loops.")
        edge = (u, v) if u < v else (v, u)
        if edge in lookup:
            raise ValueError(f"edge_index contains duplicate edge {edge}.")
        lookup[edge] = index
        indices.append(index)
    if sorted(indices) != list(range(len(edge_index))):
        raise ValueError("edge_index values must be exactly 0 .. len(edge_index)-1.")
    return lookup, len(edge_index)


def _validate_node_sequence(route: Any, route_index: int) -> list[int]:
    if isinstance(route, (str, bytes)) or not hasattr(route, "__iter__"):
        raise ValueError(f"route {route_index} must be a sequence of node indices.")
    nodes = []
    for node in route:
        nodes.append(_positive_int(node, f"route {route_index} node", minimum=0))
    if len(nodes) < 3:
        raise ValueError(
            f"route {route_index} must start at the depot, visit at least one "
            "customer and return to the depot."
        )
    if nodes[0] != nodes[-1]:
        raise ValueError(
            f"route {route_index} must start and end at the same depot node."
        )
    depot = nodes[0]
    interior = nodes[1:-1]
    if any(node == depot for node in interior):
        raise ValueError(
            f"route {route_index} contains an interior depot visit; split it into "
            "separate routes."
        )
    if len(set(interior)) != len(interior):
        raise ValueError(f"route {route_index} visits a customer more than once.")
    if any(a == b for a, b in zip(nodes[:-1], nodes[1:])):
        raise ValueError(f"route {route_index} contains a self-loop.")
    return nodes


def routes_to_edge_vector(routes: Any, edge_index: Mapping) -> np.ndarray:
    """Count undirected edge traversals across routes.

    Every route must start and end at the same depot and have at least one
    customer.  The returned vector has one exact traversal count per edge,
    stored as ``float64``.  In particular a single-customer route
    ``[0, 4, 0]`` uses undirected edge ``(0, 4)`` **twice**; counts are never
    clipped to one.  Whether such a count is compatible with a binary PyEPO
    edge variable is a separate feasible-region question.

    Args:
        routes: Sequence of node-index routes.
        edge_index: Mapping from undirected edge ``(i, j)`` (``i < j``) to
            its position in the decision/cost vector.

    Raises:
        ValueError: For malformed routes, unknown edges, or repeated customer
            visits across routes.
    """
    lookup, size = _validate_edge_index(edge_index)
    if isinstance(routes, (str, bytes)) or not hasattr(routes, "__iter__"):
        raise ValueError("routes must be a sequence of routes.")
    route_list = list(routes)
    if not route_list:
        raise ValueError("routes must contain at least one route.")

    usage = np.zeros(size, dtype=np.float64)
    seen_customers: set[int] = set()
    depot: Optional[int] = None
    for route_index, route in enumerate(route_list):
        nodes = _validate_node_sequence(route, route_index)
        if depot is None:
            depot = nodes[0]
        elif nodes[0] != depot:
            raise ValueError("all routes must start and end at the same depot.")
        for customer in nodes[1:-1]:
            if customer in seen_customers:
                raise ValueError(f"customer {customer} is visited more than once.")
            seen_customers.add(customer)
        for u, v in zip(nodes[:-1], nodes[1:]):
            edge = (u, v) if u < v else (v, u)
            if edge not in lookup:
                raise ValueError(f"edge {edge} is not present in edge_index.")
            usage[lookup[edge]] += 1.0
    return usage


class CVRPEnv:
    """Minimal stateful reference environment for a :class:`CVRPProblem`.

    Actions are node indices.  The episode starts at the depot with a full
    vehicle.  Visiting a customer consumes its demand; visiting the depot
    closes the active route and restores the full capacity.  The episode ends
    only after every customer has been visited and the vehicle has returned to
    the depot.  The caller may return to the depot early (after at least one
    customer), but consecutive depot visits are rejected.
    """

    def __init__(self, problem: CVRPProblem) -> None:
        if not isinstance(problem, CVRPProblem):
            raise TypeError("problem must be a CVRPProblem instance.")
        self.problem = problem
        self.current_node: int = problem.depot_index
        self.remaining_capacity: float = float(problem.capacity)
        self.visited_customers: set[int] = set()
        self.selected_sequence: list[int] = []
        self.completed_routes: list[list[int]] = []
        self._active_route: list[int] = []
        self.reset()

    def reset(self) -> dict[str, Any]:
        """Reset to the initial depot state and return a state snapshot."""
        depot = self.problem.depot_index
        self.current_node = depot
        self.remaining_capacity = float(self.problem.capacity)
        self.visited_customers = set()
        self.selected_sequence = [depot]
        self.completed_routes = []
        self._active_route = [depot]
        return self.get_state()

    def get_state(self) -> dict[str, Any]:
        """Return a defensive snapshot of the public state."""
        return {
            "current_node": self.current_node,
            "remaining_capacity": float(self.remaining_capacity),
            "visited_customers": set(self.visited_customers),
            "selected_sequence": list(self.selected_sequence),
            "completed_routes": [list(route) for route in self.completed_routes],
        }

    def _unvisited_customers(self) -> list[int]:
        return [
            node
            for node in self.problem.customer_nodes
            if node not in self.visited_customers
        ]

    def done(self) -> bool:
        """True once all customers are visited and the vehicle is at the depot."""
        return (
            self.current_node == self.problem.depot_index
            and len(self.visited_customers) == self.problem.num_customers
        )

    def _depot_return_allowed(self, unvisited: list[int]) -> bool:
        max_vehicles = self.problem.max_vehicles
        if max_vehicles is None:
            return True
        routes_after_return = len(self.completed_routes) + 1
        if unvisited:
            # At least one more vehicle will be needed after this route.
            return routes_after_return < max_vehicles
        return routes_after_return <= max_vehicles

    def feasible_nodes(self) -> list[int]:
        """Return the currently legal next actions in deterministic node order."""
        if self.done():
            return []
        depot = self.problem.depot_index
        unvisited = self._unvisited_customers()
        if self.current_node == depot:
            max_vehicles = self.problem.max_vehicles
            if max_vehicles is not None and len(self.completed_routes) >= max_vehicles:
                return []
            return [
                node
                for node in unvisited
                if self.problem.demand(node) <= self.remaining_capacity + _EPS
            ]

        feasible = [
            node
            for node in unvisited
            if self.problem.demand(node) <= self.remaining_capacity + _EPS
        ]
        if self._depot_return_allowed(unvisited):
            feasible.append(depot)
        return feasible

    def _illegal_action_reason(self, node: int) -> str:
        problem = self.problem
        depot = problem.depot_index
        if self.done():
            return "the episode is already complete."
        if node == depot and self.current_node == depot:
            return "consecutive depot visits are not allowed."
        if node in self.visited_customers:
            return f"customer {node} has already been visited."
        if self.current_node == depot:
            if (
                problem.max_vehicles is not None
                and len(self.completed_routes) >= problem.max_vehicles
            ):
                return "the maximum number of vehicles has already been used."
            if node != depot:
                return (
                    f"customer {node} needs {problem.demand(node):g}, which "
                    f"exceeds remaining capacity {self.remaining_capacity:g}."
                )
        if node == depot:
            unvisited = self._unvisited_customers()
            if unvisited and not self._depot_return_allowed(unvisited):
                return (
                    "returning to the depot would leave no vehicle for the "
                    f"remaining customers {unvisited}; max_vehicles="
                    f"{problem.max_vehicles}."
                )
            return "the depot is not a feasible next action."
        return (
            f"customer {node} needs {problem.demand(node):g}, which exceeds "
            f"remaining capacity {self.remaining_capacity:g}."
        )

    def step(self, node: int) -> dict[str, Any]:
        """Apply one legal action and return a state snapshot.

        Raises:
            CVRPEnvironmentError: If the action is illegal or the episode is
                already complete.  State is left unchanged on failure.
        """
        problem = self.problem
        try:
            action = _positive_int(node, "node", minimum=0)
        except ValueError as exc:
            raise CVRPEnvironmentError(str(exc)) from exc
        if action >= problem.num_nodes:
            raise CVRPEnvironmentError(
                f"node must be in [0, {problem.num_nodes - 1}], got {action}."
            )
        if action not in self.feasible_nodes():
            raise CVRPEnvironmentError(self._illegal_action_reason(action))

        depot = problem.depot_index
        if action == depot:
            self._active_route.append(depot)
            self.completed_routes.append(list(self._active_route))
            self.selected_sequence.append(depot)
            self.current_node = depot
            self.remaining_capacity = float(problem.capacity)
            self._active_route = [depot]
        else:
            demand = problem.demand(action)
            remaining = self.remaining_capacity - demand
            if remaining < -_EPS:
                raise CVRPEnvironmentError(
                    f"customer {action} exceeds remaining capacity."
                )
            self.remaining_capacity = max(0.0, remaining)
            self.visited_customers.add(action)
            self.selected_sequence.append(action)
            self._active_route.append(action)
            self.current_node = action
        return self.get_state()

    def get_routes(self) -> list[list[int]]:
        """Return completed routes; only legal after :meth:`done` is true."""
        if not self.done():
            raise CVRPEnvironmentError(
                "routes are only available after all customers are visited and "
                "the vehicle has returned to the depot."
            )
        return [list(route) for route in self.completed_routes]


# Descriptive alias for callers who prefer the longer name.
CVRPEnvironment = CVRPEnv
