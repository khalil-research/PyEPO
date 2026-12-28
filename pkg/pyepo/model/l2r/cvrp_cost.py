"""CVRP cost-to-coordinate inversion with a customer-node potential shift.

Original CVRP objective costs may be negative or non-Euclidean.  L2R needs
nonnegative pairwise distances that can be embedded in 2D.  Before running
MDS/Stress we therefore shift a possibly negative cost matrix by a node
potential ``p`` with ``p[0] = 0`` for the depot and ``p[i] = a`` for every
customer.  An edge cost changes by ``p[i] + p[j]``:

* depot-customer edges gain ``a``;
* customer-customer edges gain ``2a``;
* the diagonal stays zero.

Every legal CVRP solution gives every customer degree two, so its total
objective increases by exactly ``sum_i 2 * p[i] = 2 * n_customers * a``,
independent of the number of used vehicles.  ``a`` is chosen as the smallest
value that makes all off-diagonal geometry costs nonnegative.

The original cost matrix is never modified.  The returned coordinates are a
2D proxy for the shifted geometry, not a claim that the original costs are
Euclidean.  Final route objectives are always evaluated on the original
matrix by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .geometry import _validate_cost_matrix, _validate_tolerance
from .mds import _mds_embedding, _validated_matrix, refine_stress

__all__ = [
    "CVRPCostInversion",
    "invert_cvrp_costs",
    "potential_shift_cvrp_costs",
]


@dataclass(frozen=True)
class CVRPCostInversion:
    """Result of inverting a CVRP cost matrix into 2D proxy coordinates.

    ``original_cost_matrix`` is an untouched float64 copy of the input.
    ``geometry_cost_matrix`` is nonnegative and equals
    ``C + p_i + p_j`` with potential ``p = [0, a, ..., a]``; its diagonal is
    zero.  ``potential_shift`` is ``a`` and ``objective_offset`` is
    ``2 * n_customers * a``, the constant added to every legal CVRP solution
    objective by the transform.  Stress values are measured on the shifted
    geometry matrix.
    """

    original_cost_matrix: np.ndarray
    geometry_cost_matrix: np.ndarray
    potential_shift: float
    objective_offset: float
    initial_coords: np.ndarray
    refined_coords: np.ndarray
    initial_stress: float
    final_stress: float
    mds_kind: str
    stress_skipped: bool

    @property
    def coords(self) -> np.ndarray:
        """Alias for the final (Stress-refined when needed) coordinates."""
        return self.refined_coords

    @property
    def shift(self) -> float:
        """Alias for the customer-node potential value ``a``."""
        return self.potential_shift


def _depot_and_customer_masks(num_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    depot_edges = np.zeros((num_nodes, num_nodes), dtype=bool)
    depot_edges[0, 1:] = True
    depot_edges[1:, 0] = True

    customer_edges = np.zeros((num_nodes, num_nodes), dtype=bool)
    if num_nodes > 2:
        customer_edges[1:, 1:] = ~np.eye(num_nodes - 1, dtype=bool)
    return depot_edges, customer_edges


def _shift_validated_matrix(matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """Apply the minimal customer-node potential to a validated matrix."""
    n = int(matrix.shape[0])
    depot_edges, customer_edges = _depot_and_customer_masks(n)

    def required_shift(current: float, candidate: np.ndarray) -> float:
        if candidate.size == 0:
            return current
        return max(current, -float(np.min(candidate)))

    shift = 0.0
    if n > 1:
        depot_values = matrix[depot_edges]
        customer_values = matrix[customer_edges]
        if depot_values.size:
            shift = required_shift(shift, depot_values)
        if customer_values.size:
            shift = max(shift, -0.5 * float(np.min(customer_values)))

    # Adding a decimal shift can leave an ulp-sized negative residue at a zero
    # entry.  Recompute the exact requirement from the shifted matrix and bump
    # ``a`` only for that rounding residue; never clip individual edge costs.
    shifted = matrix.copy()
    for _ in range(3):
        potential = np.full(n, shift, dtype=np.float64)
        potential[0] = 0.0
        shifted = matrix + potential[:, None] + potential[None, :]
        np.fill_diagonal(shifted, 0.0)

        residual = 0.0
        if n > 1:
            depot_residual = float(np.min(shifted[depot_edges]))
            if depot_residual < 0.0:
                residual = max(residual, -depot_residual)
            if customer_edges.any():
                customer_residual = float(np.min(shifted[customer_edges]))
                if customer_residual < 0.0:
                    residual = max(residual, -0.5 * customer_residual)
        if residual == 0.0:
            return shifted, float(shift)
        shift += residual

    off_diagonal = shifted[~np.eye(n, dtype=bool)]
    if off_diagonal.size and float(np.min(off_diagonal)) < 0.0:
        raise ValueError(
            "Failed to make every off-diagonal CVRP geometry cost nonnegative."
        )
    return shifted, float(shift)


def potential_shift_cvrp_costs(
    C: Any, *, tolerance: float = 1e-8
) -> tuple[np.ndarray, float]:
    """Return a nonnegative CVRP geometry matrix and its node-potential shift.

    The input may contain negative off-diagonal costs.  With depot index 0 the
    minimal customer potential is

    ``a = max(0, -min(depot_edges), -min(customer_edges) / 2)``.

    The returned matrix has depot edges increased by ``a``, customer-customer
    edges increased by ``2a`` and a zero diagonal.  No absolute value or
    per-edge clipping is used.  The input matrix is not modified.
    """
    validated_tolerance = _validate_tolerance(tolerance)
    base, _ = _validate_cost_matrix(
        C, validated_tolerance, allow_negative=True
    )
    return _shift_validated_matrix(base)


def invert_cvrp_costs(
    C: Any,
    *,
    max_iter: int = 500,
    tolerance: float = 1e-9,
    skip_tolerance: float = 1e-10,
    validation_tolerance: float = 1e-8,
) -> CVRPCostInversion:
    """Invert a CVRP cost matrix into 2D coordinates.

    Nonnegative Euclidean 2D matrices are recovered exactly by Classical MDS
    (Stress refinement is skipped when the initial representation is already
    numerically exact).  Other nonnegative matrices use Classical MDS followed
    by uniform Stress refinement.  Negative costs are first transformed with
    the minimal customer-node potential described in
    :func:`potential_shift_cvrp_costs`; MDS/Stress then operate on that
    nonnegative shifted geometry while ``original_cost_matrix`` is retained
    unchanged for final objective evaluation.
    """
    validation_tolerance = _validate_tolerance(validation_tolerance)
    tolerance = _validate_tolerance(tolerance)
    skip_tolerance = _validate_tolerance(skip_tolerance)

    base = _validated_matrix(
        C, validation_tolerance, allow_negative=True
    )
    num_nodes = int(base.shape[0])
    if num_nodes < 2:
        raise ValueError(
            "CVRP cost inversion requires a depot and at least one customer."
        )

    original = np.asarray(C, dtype=np.float64)
    geometry_cost_matrix, shift = _shift_validated_matrix(base)
    initial_coords, mds_info = _mds_embedding(
        geometry_cost_matrix, tolerance=validation_tolerance
    )
    refinement = refine_stress(
        geometry_cost_matrix,
        initial_coords,
        max_iter=max_iter,
        tolerance=tolerance,
        skip_tolerance=skip_tolerance,
        validation_tolerance=validation_tolerance,
    )
    objective_offset = 2.0 * float(num_nodes - 1) * float(shift)

    return CVRPCostInversion(
        original_cost_matrix=original.copy(),
        geometry_cost_matrix=geometry_cost_matrix.copy(),
        potential_shift=float(shift),
        objective_offset=float(objective_offset),
        initial_coords=initial_coords.copy(),
        refined_coords=refinement.coords.copy(),
        initial_stress=float(refinement.initial_stress),
        final_stress=float(refinement.final_stress),
        mds_kind=str(mds_info["mds_kind"]),
        stress_skipped=bool(refinement.skipped),
    )
