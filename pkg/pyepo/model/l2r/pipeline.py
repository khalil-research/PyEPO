"""Minimal cost-vector -> MDS -> stress -> L2R CVRP pipeline.

The pipeline does not retrain or modify L2R. The L2R network still searches
using the Euclidean geometry of its 2D proxy coordinates (after its own
uniform coordinate normalization); when the original cost matrix is not
Euclidean in 2D, that proxy geometry is only an approximation. The returned
route is always priced with the original cost matrix.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from numbers import Integral
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

from .cvrp_cost import potential_shift_cvrp_costs
from .cvrp_inference import CVRPInferenceAdapter
from .cvrp_input import normalize_demands, normalize_global_coordinates
from .cvrp_repair import repair_cvrp_routes
from .geometry import _validate_tolerance
from .mds import (
    StressResult,
    _mds_embedding,
    _validate_coords,
    _validated_matrix,
    refine_stress,
)
from .vrp import L2RSolutionError

if TYPE_CHECKING:
    import torch

__all__ = [
    "L2RInput",
    "PipelineResult",
    "adapt_l2r_input",
    "run_l2r",
    "solve_cvrp_from_model",
    "solve_cvrp_pipeline",
    "solve_from_model",
    "solve_pipeline",
]


@dataclass(frozen=True)
class L2RInput:
    """The inputs handed to L2R, including its effective model tensors.

    ``coords`` is the raw proxy coordinate array ``X_star`` passed to
    ``L2RSolver.solve``. L2R itself applies one translation and one uniform
    positive scale:

    ``normalized_coords = (coords - xy_offset) / xy_scale``

    The three tensors are the float32/device inputs that the L2R environment
    actually receives: depot ``(1, 1, 2)``, customer coordinates
    ``(1, n-1, 2)`` and capacity-normalized customer demands ``(1, n-1)``.
    No axis is scaled independently.
    """

    coords: np.ndarray
    normalized_coords: np.ndarray
    xy_offset: np.ndarray
    xy_scale: float
    demands: np.ndarray
    capacity: float
    depot_xy: "torch.Tensor"
    node_xy: "torch.Tensor"
    node_demand: "torch.Tensor"

    @property
    def validation_data(self) -> dict[str, "torch.Tensor"]:
        """The tensor dictionary consumed by ``CVRPEnv.load_problems``."""
        return {
            "depot_xy": self.depot_xy,
            "node_xy": self.node_xy,
            "node_demand": self.node_demand,
        }


@dataclass(frozen=True)
class PipelineResult:
    """Outputs retained by one run of the minimal pipeline.

    ``cost_matrix`` is the untouched original matrix and ``route_cost`` and
    ``objective`` are evaluated on it. ``geometry_cost_matrix`` is the
    nonnegative proxy actually used for MDS and stress.  With the legacy
    ``cost_transform="uniform"`` it equals the original matrix plus the
    uniform off-diagonal ``cost_shift``.  With
    ``cost_transform="cvrp_potential"`` it equals ``C + p_i + p_j`` where
    ``p[depot] = 0`` and ``p[customer] = cost_shift``; every legal CVRP
    solution then gains the constant ``2 * n_customers * cost_shift`` in the
    shifted objective, which is used only as a geometric proxy.
    ``initial_stress`` and ``final_stress`` are evaluated on
    ``geometry_cost_matrix``, not on the shifted objective.

    ``decision_vector`` is the complete-graph undirected edge indicator in
        PyEPO upper-triangle edge order, ``cost_vector`` is its edge-cost vector
    ``q`` from the original matrix, and ``objective`` is ``q @ decision_vector``.
    ``mds_kind`` records the double-centred spectral branch used for ``X0``.
    ``inference_adapter`` is the retaining adapter used for
    ``cost_transform="cvrp_potential"``; it exposes the original cost matrix
    and true-cost row/local-submatrix helpers for future cost injection.
    ``raw_routes`` keeps the L2R output before any PyEPO feasibility repair.
    ``repair_applied`` and ``repair_actions`` record whether the basic
    insertion repair rebuilt routes and what it did; ``routes`` is always the
    final strict PyEPO-feasible route list.
    """

    cost_matrix: np.ndarray
    initial_coords: np.ndarray
    refined_coords: np.ndarray
    initial_stress: float
    final_stress: float
    l2r_input: L2RInput
    routes: list[list[int]]
    route_cost: float
    decision_vector: np.ndarray | None = None
    cost_vector: np.ndarray | None = None
    objective: float | None = None
    geometry_cost_matrix: np.ndarray | None = None
    cost_shift: float = 0.0
    mds_kind: str | None = None
    cost_transform: str = "uniform"
    inference_adapter: Any = None
    raw_routes: list[list[int]] | None = None
    repair_applied: bool = False
    repair_actions: tuple[str, ...] = ()


def _instance_value(instance_data: Any, name: str) -> Any:
    if isinstance(instance_data, Mapping):
        if name not in instance_data:
            raise ValueError(f"instance_data is missing required field {name!r}.")
        return instance_data[name]
    if hasattr(instance_data, name):
        return getattr(instance_data, name)
    raise ValueError(f"instance_data is missing required attribute {name!r}.")


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Integral, np.integer)):
        raise ValueError(f"{name} must be a positive integer.")
    integer = int(value)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return integer


def _validate_instance(instance_data: Any, num_nodes: int):
    if num_nodes < 2:
        raise ValueError("The L2R pipeline requires a depot and at least one customer.")
    try:
        demands = np.asarray(_instance_value(instance_data, "demands"), dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("demands must be a one-dimensional numeric array.") from exc
    if demands.shape != (num_nodes - 1,):
        raise ValueError(
            f"demands must have shape ({num_nodes - 1},), got {demands.shape}."
        )
    if not np.isfinite(demands).all():
        raise ValueError("demands must contain only finite values.")
    if np.any(demands < 0.0):
        raise ValueError("demands must be non-negative.")

    capacity_value = _instance_value(instance_data, "capacity")
    try:
        capacity_array = np.asarray(capacity_value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("capacity must be a finite positive scalar.") from exc
    if capacity_array.ndim != 0:
        raise ValueError("capacity must be a finite positive scalar.")
    capacity = float(capacity_array)
    if not math.isfinite(capacity) or capacity <= 0.0:
        raise ValueError("capacity must be a finite positive scalar.")
    if np.any(demands > capacity):
        raise ValueError("each customer demand must not exceed capacity.")

    num_vehicle = _positive_int(
        _instance_value(instance_data, "num_vehicle"), "num_vehicle"
    )
    return demands, capacity, num_vehicle


def _instance_device(instance_data: Any, device: Any = None) -> Any:
    if device is not None:
        return device
    if isinstance(instance_data, Mapping):
        value = instance_data.get("device")
    else:
        value = getattr(instance_data, "device", None)
        if value is None:
            value = getattr(instance_data, "_device", None)
    return "cpu" if value is None else value


def _pipeline_device(instance_data: Any, solver: Any) -> Any:
    """Prefer the instance's device, then the solver's, then CPU."""
    if isinstance(instance_data, Mapping):
        value = instance_data.get("device")
    else:
        value = getattr(instance_data, "device", None)
        if value is None:
            value = getattr(instance_data, "_device", None)
    if value is None:
        value = getattr(solver, "device", None)
    return "cpu" if value is None else value


def adapt_l2r_input(coords: Any, instance_data: Any, *, device: Any = None) -> L2RInput:
    """Convert refined 2D coordinates into the native L2R input layout.

    ``instance_data`` is a mapping or object providing ``demands`` and
    ``capacity`` (for example an ``L2RVRPModel`` or a dict). Node 0 is the
    depot. The conversion mirrors ``L2RSolver.solve`` in L2R/inference.py:
    one translation by the per-axis minimum, one uniform positive scale (the
    larger coordinate range), and demands divided by capacity. It then builds
    the float32 tensors in an explicit batch dimension of 1.
    """
    import torch

    # Get demands first so the coordinate validator can check the node count.
    try:
        demands_raw = np.asarray(
            _instance_value(instance_data, "demands"), dtype=np.float64
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("demands must be a one-dimensional numeric array.") from exc
    if demands_raw.ndim != 1:
        raise ValueError("demands must be a one-dimensional numeric array.")
    num_nodes = int(demands_raw.shape[0]) + 1
    _validate_coords(coords, num_nodes)
    coordinate_normalization = normalize_global_coordinates(coords)
    coords_arr = coordinate_normalization.coordinates

    capacity_raw = np.asarray(_instance_value(instance_data, "capacity"), dtype=np.float64)
    if capacity_raw.ndim != 0:
        raise ValueError("capacity must be a finite positive scalar.")
    capacity = float(capacity_raw)
    if not math.isfinite(capacity) or capacity <= 0.0:
        raise ValueError("capacity must be a finite positive scalar.")
    normalized_demand_data = normalize_demands(demands_raw, capacity)
    normalized_demands = np.asarray(normalized_demand_data, dtype=np.float64)

    # Same normalization as L2RSolver.solve in L2R/inference.py.
    xy_min = coordinate_normalization.offset
    scale = coordinate_normalization.scale
    normalized_xy = coordinate_normalization.normalized_coordinates

    torch_device = _instance_device(instance_data, device)
    try:
        torch_device = torch.device(torch_device)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid device: {torch_device!r}") from exc

    depot_xy = torch.from_numpy(
        np.ascontiguousarray(normalized_xy[:1], dtype=np.float32)
    ).unsqueeze(0).to(torch_device)
    node_xy = torch.from_numpy(
        np.ascontiguousarray(normalized_xy[1:], dtype=np.float32)
    ).unsqueeze(0).to(torch_device)
    node_demand = torch.from_numpy(
        np.ascontiguousarray(normalized_demands, dtype=np.float32)
    ).unsqueeze(0).to(torch_device)

    return L2RInput(
        coords=coords_arr,
        normalized_coords=normalized_xy,
        xy_offset=np.asarray(xy_min, dtype=np.float64).copy(),
        xy_scale=scale,
        demands=demands_raw.copy(),
        capacity=capacity,
        depot_xy=depot_xy,
        node_xy=node_xy,
        node_demand=node_demand,
    )


def run_l2r(l2r_input: L2RInput, solver: Any) -> list[list[int]]:
    """Run the native ``L2RSolver.solve`` on an adapted input.

    The raw proxy coordinates are passed to L2R, which performs the same
    uniform normalization internally. After the call, its recorded
    normalization parameters are checked against the adapter; this detects
    drift without reimplementing the neural network or search rollout.
    """
    if not isinstance(l2r_input, L2RInput):
        raise TypeError("l2r_input must be created by adapt_l2r_input.")
    routes = solver.solve(l2r_input.coords, l2r_input.demands, l2r_input.capacity)

    actual_scale = getattr(solver, "last_coordinate_scale", None)
    if actual_scale is not None:
        if not math.isclose(
            float(actual_scale), l2r_input.xy_scale, rel_tol=1e-9, abs_tol=1e-12
        ):
            raise RuntimeError(
                "L2R coordinate normalization scale differs from the adapted input: "
                f"{actual_scale!r} != {l2r_input.xy_scale!r}."
            )
    actual_offset = getattr(solver, "last_coordinate_offset", None)
    if actual_offset is not None and not np.allclose(
        np.asarray(actual_offset, dtype=np.float64),
        l2r_input.xy_offset,
        rtol=1e-9,
        atol=1e-12,
    ):
        raise RuntimeError(
            "L2R coordinate normalization offset differs from the adapted input."
        )
    return routes


def _validate_routes(routes: Any, num_nodes: int, demands: np.ndarray,
                     capacity: float, num_vehicle: int) -> list[list[int]]:
    """Check the same basic CVRP feasibility constraints as PyEPO V0.1."""
    if not isinstance(routes, (list, tuple)):
        raise L2RSolutionError("L2R routes must be a list of routes.")
    if len(routes) > num_vehicle:
        raise L2RSolutionError(
            f"Too many vehicles: L2R used {len(routes)} routes, but {num_vehicle} are allowed."
        )

    visited: list[int] = []
    clean_routes: list[list[int]] = []
    for route_index, route in enumerate(routes):
        if not isinstance(route, (list, tuple, np.ndarray)):
            raise L2RSolutionError(f"Route {route_index} is not a sequence of node indices.")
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
        nodes = [int(node) for node in nodes]
        if nodes[0] != 0 or nodes[-1] != 0:
            raise L2RSolutionError(f"Route {route_index} must start and end at depot 0.")
        customers = nodes[1:-1]
        if not customers:
            raise L2RSolutionError(f"Route {route_index} has no customers.")
        if len(customers) == 1:
            raise L2RSolutionError(
                f"Route {route_index} is a single-customer route; this is not allowed."
            )
        if any(node <= 0 or node >= num_nodes for node in customers):
            raise L2RSolutionError(
                f"Route {route_index} contains an invalid customer index: {customers}."
            )
        if len(set(customers)) != len(customers):
            raise L2RSolutionError(
                f"Route {route_index} visits a customer more than once: {customers}."
            )
        load = float(sum(float(demands[node - 1]) for node in customers))
        if load > capacity + 1e-9:
            raise L2RSolutionError(
                f"Route {route_index} exceeds capacity: {load:g} > {capacity:g}."
            )
        visited.extend(customers)
        clean_routes.append(nodes)

    if len(visited) != num_nodes - 1 or sorted(visited) != list(range(1, num_nodes)):
        raise L2RSolutionError(
            "Every customer must be visited exactly once; got "
            f"{sorted(visited)} for customers 1..{num_nodes - 1}."
        )
    return clean_routes


def _route_cost(cost_matrix: np.ndarray, routes: list[list[int]]) -> float:
    total = 0.0
    for route in routes:
        for i, j in zip(route[:-1], route[1:]):
            total += float(cost_matrix[i, j])
    if not math.isfinite(total):
        raise L2RSolutionError("Route cost under the original cost matrix is not finite.")
    return total


def _shift_negative_costs(matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """Return a nonnegative proxy matrix and the uniform shift used for it.

    The shift is added to every off-diagonal entry and the diagonal is kept at
    zero. It is a geometric preprocessing step only: it changes edge prices
    by a constant per edge and therefore does not preserve the original
    objective in general. Callers must evaluate routes on the original matrix.
    """
    minimum = float(np.min(matrix))
    if minimum >= 0.0:
        return matrix.copy(), 0.0
    shift = -minimum
    shifted = matrix + shift
    np.fill_diagonal(shifted, 0.0)
    # Adding -minimum should make every entry nonnegative; this guard only
    # handles a possible rounding residue at zero.
    if np.any(shifted < 0.0):
        shifted = np.maximum(shifted, 0.0)
    return shifted, float(shift)


def _route_decision_vector(num_nodes: int, routes: list[list[int]]) -> np.ndarray:
    """Build the undirected edge indicator vector in PyEPO upper-triangle order."""
    upper = np.triu_indices(num_nodes, k=1)
    lookup = {
        (int(i), int(j)): index
        for index, (i, j) in enumerate(zip(upper[0], upper[1]))
    }
    weights = np.zeros(len(lookup), dtype=np.float64)
    for route in routes:
        for i, j in zip(route[:-1], route[1:]):
            if i == j:
                raise L2RSolutionError("A route contains a self-loop at the depot.")
            key = (i, j) if i < j else (j, i)
            if key not in lookup:
                raise L2RSolutionError(
                    f"Route edge {key} is not an undirected edge of the instance."
                )
            weights[lookup[key]] += 1.0
    if not np.all((weights == 0.0) | (weights == 1.0)):
        raise L2RSolutionError(
            "The route decision vector is not strictly binary."
        )
    return weights


def solve_pipeline(
    C: Any,
    instance_data: Any,
    solver: Any,
    *,
    max_iter: int = 500,
    tolerance: float = 1e-9,
    skip_tolerance: float = 1e-10,
    validation_tolerance: float = 1e-8,
    cost_transform: str = "uniform",
    repair_infeasible_routes: bool | None = None,
) -> PipelineResult:
    """Run q/C -> optional cost shift -> MDS -> stress -> adapted L2R -> (w, qᵀw).

    ``C`` is the original CVRP pairwise cost matrix. Negative off-diagonal
    costs are allowed; they are retained unchanged in ``cost_matrix`` and are
    shifted only for the geometric proxy.  The default legacy
    ``cost_transform="uniform"`` adds ``cost_shift`` to every off-diagonal
    entry (it preserves TSP-style fixed-edge-count rankings, not general CVRP
    rankings).  ``cost_transform="cvrp_potential"`` instead adds
    ``cost_shift`` to depot edges and ``2 * cost_shift`` to customer-customer
    edges with the minimal value making all geometry costs nonnegative; every
    legal CVRP solution then gains the same constant
    ``2 * n_customers * cost_shift`` before original-cost evaluation.  The
    :func:`solve_cvrp_pipeline` wrapper selects that CVRP transform.

    ``geometry_cost_matrix``, ``initial_coords``, ``refined_coords`` and the
    stress values all refer to the shifted nonnegative proxy. MDS classifies
    its double-centred spectrum as exact rank<=2, PSD rank>2, or non-PSD and
    uses the two largest nonnegative eigendirections before stress refinement.
    ``instance_data`` provides ``demands``, ``capacity``, ``num_vehicle`` and
    optionally ``device``. ``solver`` is a real ``L2RSolver`` (or a compatible
    object implementing ``solve(coords, demands, capacity)``).

    ``repair_infeasible_routes`` controls the basic insertion repair for
    single-customer routes and vehicle-count overflow.  ``None`` (default)
    enables it only for the ``cvrp_potential`` transform, preserving legacy
    ``uniform`` behaviour.  With repair enabled, ``routes`` is the repaired
    PyEPO-feasible solution while ``raw_routes`` keeps the original L2R
    output; if the heuristic cannot repair the routes, an explicit
    :class:`L2RRouteRepairError` is raised.

    The returned ``cost_matrix`` is an unmodified copy of ``C``; ``route_cost``
    and ``objective`` are evaluated on it, never on the surrogate geometry.
    """
    if cost_transform not in {"uniform", "cvrp_potential"}:
        raise ValueError(
            "cost_transform must be 'uniform' or 'cvrp_potential', "
            f"got {cost_transform!r}."
        )
    if repair_infeasible_routes is None:
        repair_infeasible_routes = cost_transform == "cvrp_potential"
    elif not isinstance(repair_infeasible_routes, (bool, np.bool_)):
        raise ValueError("repair_infeasible_routes must be a bool or None.")
    repair_infeasible_routes = bool(repair_infeasible_routes)
    validation_tolerance = _validate_tolerance(validation_tolerance)
    # Accept negative costs for the explicit shift, but keep an untouched copy
    # for final evaluation. Other invalid matrix shapes/values still raise.
    base_matrix = _validated_matrix(
        C, validation_tolerance, allow_negative=True
    )
    if base_matrix.shape[0] < 2:
        raise ValueError("The L2R pipeline requires a depot and at least one customer.")
    cost_matrix = np.array(C, dtype=np.float64, copy=True)
    num_nodes = int(cost_matrix.shape[0])
    demands, capacity, num_vehicle = _validate_instance(instance_data, num_nodes)

    if cost_transform == "uniform":
        geometry_cost_matrix, cost_shift = _shift_negative_costs(base_matrix)
    else:
        geometry_cost_matrix, cost_shift = potential_shift_cvrp_costs(
            base_matrix, tolerance=validation_tolerance
        )
    X0, mds_info = _mds_embedding(
        geometry_cost_matrix, tolerance=validation_tolerance
    )
    refinement: StressResult = refine_stress(
        geometry_cost_matrix,
        X0,
        max_iter=max_iter,
        tolerance=tolerance,
        skip_tolerance=skip_tolerance,
        validation_tolerance=validation_tolerance,
    )
    X_star = refinement.coords

    inference_adapter: CVRPInferenceAdapter | None = None
    if cost_transform == "cvrp_potential":
        if isinstance(solver, CVRPInferenceAdapter):
            solver.set_original_cost_matrix(
                cost_matrix, tolerance=validation_tolerance
            )
            inference_adapter = solver
        else:
            inference_adapter = CVRPInferenceAdapter(
                solver, original_cost_matrix=cost_matrix
            )
        solver = inference_adapter

    device = _pipeline_device(instance_data, solver)
    l2r_input = adapt_l2r_input(X_star, instance_data, device=device)
    raw_output = run_l2r(l2r_input, solver)

    repair_applied = False
    repair_actions: tuple[str, ...] = ()
    if repair_infeasible_routes:
        repair = repair_cvrp_routes(
            raw_output,
            cost_matrix,
            demands,
            capacity,
            num_vehicle,
        )
        raw_routes = [[int(node) for node in route] for route in raw_output]
        routes = _validate_routes(
            repair.routes, num_nodes, demands, capacity, num_vehicle
        )
        repair_applied = bool(repair.applied)
        repair_actions = tuple(repair.actions)
    else:
        routes = _validate_routes(
            raw_output, num_nodes, demands, capacity, num_vehicle
        )
        raw_routes = [list(route) for route in routes]
    route_cost = _route_cost(cost_matrix, routes)

    upper = np.triu_indices(num_nodes, k=1)
    decision_vector = _route_decision_vector(num_nodes, routes)
    cost_vector = cost_matrix[upper].copy()
    objective = float(cost_vector @ decision_vector)

    return PipelineResult(
        cost_matrix=cost_matrix,
        initial_coords=X0.copy(),
        refined_coords=X_star.copy(),
        initial_stress=float(refinement.initial_stress),
        final_stress=float(refinement.final_stress),
        l2r_input=l2r_input,
        routes=routes,
        route_cost=route_cost,
        decision_vector=decision_vector,
        cost_vector=cost_vector,
        objective=objective,
        geometry_cost_matrix=geometry_cost_matrix,
        cost_shift=float(cost_shift),
        mds_kind=str(mds_info["mds_kind"]),
        cost_transform=cost_transform,
        inference_adapter=inference_adapter,
        raw_routes=raw_routes,
        repair_applied=repair_applied,
        repair_actions=repair_actions,
    )


def solve_cvrp_pipeline(
    C: Any,
    instance_data: Any,
    solver: Any,
    *,
    max_iter: int = 500,
    tolerance: float = 1e-9,
    skip_tolerance: float = 1e-10,
    validation_tolerance: float = 1e-8,
    repair_infeasible_routes: bool = True,
) -> PipelineResult:
    """CVRP pipeline using the minimal customer-node potential shift.

    This is :func:`solve_pipeline` with ``cost_transform="cvrp_potential"``.
    It runs through :class:`CVRPInferenceAdapter`, which retains the original
    cost matrix for true-cost lookups without changing L2R's rollout.  By
    default, single-customer routes and vehicle-count overflow are passed
    through the basic capacity-feasible insertion repair.
    """
    return solve_pipeline(
        C,
        instance_data,
        solver,
        max_iter=max_iter,
        tolerance=tolerance,
        skip_tolerance=skip_tolerance,
        validation_tolerance=validation_tolerance,
        cost_transform="cvrp_potential",
        repair_infeasible_routes=repair_infeasible_routes,
    )


def solve_from_model(
    model: Any,
    cost_vector: Any,
    *,
    max_iter: int = 500,
    tolerance: float = 1e-9,
    skip_tolerance: float = 1e-10,
    validation_tolerance: float = 1e-8,
    solver: Any = None,
    cost_transform: str = "uniform",
    repair_infeasible_routes: bool | None = None,
) -> PipelineResult:
    """Build ``C`` through the existing ``L2RVRPModel.setObj`` and run the pipeline.

    Reusing ``setObj`` keeps the cost-vector layout identical to PyEPO: entry
    ``k`` is the cost of undirected edge ``model.edges[k] = (i, j)``. The
    correspondence is checked explicitly below before the cost is attributed
    to routes. The returned objective is the route cost under that matrix
    and is cross-checked against ``model.c @ x`` through PyEPO's existing
    route-to-decision-vector validator.
    """
    model.setObj(cost_vector)
    cost_matrix = np.array(model.C, dtype=np.float64, copy=True)
    edges = list(model.edges)
    if len(edges) != model.num_cost or model.c.shape != (model.num_cost,):
        raise ValueError("PyEPO edge and cost-vector lengths are inconsistent.")
    rows = np.fromiter((edge[0] for edge in edges), dtype=np.intp, count=len(edges))
    cols = np.fromiter((edge[1] for edge in edges), dtype=np.intp, count=len(edges))
    if not np.array_equal(cost_matrix[rows, cols], model.c):
        raise ValueError(
            "PyEPO cost-vector edge order is inconsistent with L2RVRPModel.C."
        )
    if not np.array_equal(cost_matrix, cost_matrix.T):
        raise ValueError("L2RVRPModel.C must be symmetric.")

    if solver is None:
        solver = model._get_solver()

    result = solve_pipeline(
        cost_matrix,
        model,
        solver,
        max_iter=max_iter,
        tolerance=tolerance,
        skip_tolerance=skip_tolerance,
        validation_tolerance=validation_tolerance,
        cost_transform=cost_transform,
        repair_infeasible_routes=repair_infeasible_routes,
    )
    x = model.routes_to_x(result.routes)
    objective = float(model.c @ x)
    if not math.isclose(
        objective, result.route_cost, rel_tol=1e-9, abs_tol=1e-9
    ):
        raise RuntimeError(
            "Route cost under C and PyEPO objective under the cost vector disagree: "
            f"{result.route_cost!r} != {objective!r}."
        )
    if result.decision_vector is None or not np.allclose(
        result.decision_vector, np.asarray(x, dtype=np.float64),
        rtol=0.0, atol=0.0,
    ):
        raise RuntimeError(
            "Pipeline decision vector is inconsistent with PyEPO edge ordering."
        )
    if result.objective is None or not math.isclose(
        result.objective, objective, rel_tol=1e-9, abs_tol=1e-9
    ):
        raise RuntimeError(
            "Pipeline objective qᵀw is inconsistent with the PyEPO objective."
        )
    return replace(
        result,
        decision_vector=np.asarray(x, dtype=np.float64).copy(),
        cost_vector=np.array(model.c, dtype=np.float64, copy=True),
        objective=objective,
    )


def solve_cvrp_from_model(
    model: Any,
    cost_vector: Any,
    *,
    max_iter: int = 500,
    tolerance: float = 1e-9,
    skip_tolerance: float = 1e-10,
    validation_tolerance: float = 1e-8,
    solver: Any = None,
    repair_infeasible_routes: bool = True,
) -> PipelineResult:
    """Build the matrix from a PyEPO cost vector and solve via CVRP transform.

    This reuses ``model.setObj`` for the PyEPO edge ordering and selects the
    potential-shift CVRP pipeline.  The PyEPO-compatible feasibility checks
    in :func:`solve_from_model` still apply, and the returned objective is
    priced on the original (unshifted) cost vector.  By default, single-
    customer routes and vehicle-count overflow are passed through the basic
    capacity-feasible insertion repair.
    """
    return solve_from_model(
        model,
        cost_vector,
        max_iter=max_iter,
        tolerance=tolerance,
        skip_tolerance=skip_tolerance,
        validation_tolerance=validation_tolerance,
        solver=solver,
        cost_transform="cvrp_potential",
        repair_infeasible_routes=repair_infeasible_routes,
    )
