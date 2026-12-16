"""CVRP inference adapter with retained original costs and local cost lookups.

L2R's native rollout still uses its proxy 2D geometry and its original
candidate-selection masks.  This module only prepares for future true-cost
injection: an adapter can retain the untouched original CVRP cost matrix and
extract the true costs for the current L2R neighbor layout.  It does not
replace Distance Bias or change any candidate filtering.

Masked candidate slots are represented by ``NaN`` in the returned arrays, so
padding positions stay aligned with L2R's local tensors without being mistaken
for real depot/current costs.
"""

from __future__ import annotations

import copy
from numbers import Integral
from typing import Any

import numpy as np

from .geometry import _validate_cost_matrix, _validate_tolerance

__all__ = [
    "CVRPInferenceAdapter",
    "true_cost_row",
    "local_true_cost_submatrix",
]


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach") and callable(value.detach):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _validate_cost_lookup_matrix(cost_matrix: Any) -> np.ndarray:
    array = _to_numpy(cost_matrix)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError(
            "cost_matrix must be a square two-dimensional array; "
            f"got shape {array.shape}."
        )
    if array.shape[0] < 1:
        raise ValueError("cost_matrix must contain at least one node.")
    if (
        not np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.complexfloating)
    ):
        raise ValueError("cost_matrix must contain real numbers.")
    values = np.asarray(array, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("cost_matrix must contain only finite values.")
    # Use a read-only view so the caller's original matrix is never modified.
    values = values.copy()
    values.flags.writeable = False
    return values


def _as_node(value: Any, name: str, num_nodes: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Integral, np.integer)
    ):
        raise ValueError(f"{name} must be an integer node index.")
    node = int(value)
    if not 0 <= node < num_nodes:
        raise ValueError(f"{name} must be in [0, {num_nodes - 1}], got {node}.")
    return node


def _candidate_indices_and_mask(
    candidate_nodes: Any, mask: Any, num_nodes: int
) -> tuple[np.ndarray, np.ndarray]:
    raw = _to_numpy(candidate_nodes)
    if raw.ndim != 1:
        raise ValueError(
            "candidate_nodes must be a one-dimensional sequence of node indices."
        )
    nodes: list[int] = []
    for value in raw.tolist():
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (Integral, np.integer)
        ):
            raise ValueError(
                "candidate_nodes must contain integer node indices."
            )
        nodes.append(int(value))
    nodes_array = np.asarray(nodes, dtype=np.intp)
    count = len(nodes)

    if mask is None:
        valid = np.ones(count, dtype=bool)
    else:
        raw_mask = _to_numpy(mask)
        if raw_mask.size != count:
            raise ValueError(
                "mask must have the same number of elements as candidate_nodes."
            )
        valid = raw_mask.reshape(-1).astype(bool, copy=False)

    for node, keep in zip(nodes, valid):
        if bool(keep) and not 0 <= node < num_nodes:
            raise ValueError(
                f"valid candidate node must be in [0, {num_nodes - 1}], got {node}."
            )
    return nodes_array, valid


def true_cost_row(
    cost_matrix: Any,
    current_node: int,
    candidate_nodes: Any,
    *,
    mask: Any = None,
) -> np.ndarray:
    """Extract ``cost_matrix[current_node, candidate]`` in candidate order.

    Args:
        cost_matrix: Square finite real matrix; negative and non-Euclidean
            entries are preserved as-is.
        current_node: Global node index of the current node.
        candidate_nodes: One-dimensional sequence of candidate global indices.
        mask: Optional boolean mask aligned with ``candidate_nodes``.  ``NaN``
            marks masked-out slots; their node values need not be in range.
            If omitted, every candidate is treated as valid.

    Returns:
        A float64 vector of length ``len(candidate_nodes)``.  Masked slots are
        ``NaN``; all valid slots are priced directly from the original matrix.
    """
    matrix = _validate_cost_lookup_matrix(cost_matrix)
    num_nodes = int(matrix.shape[0])
    current = _as_node(current_node, "current_node", num_nodes)
    nodes, valid = _candidate_indices_and_mask(
        candidate_nodes, mask, num_nodes
    )
    row = np.full(nodes.shape, np.nan, dtype=np.float64)
    if valid.any():
        row[valid] = matrix[current, nodes[valid]]
    return row


def local_true_cost_submatrix(
    cost_matrix: Any,
    current_node: int,
    candidate_nodes: Any,
    *,
    depot_index: int = 0,
    mask: Any = None,
) -> np.ndarray:
    """Extract the true-cost submatrix for L2R's local coordinate layout.

    The node order is ``[depot, current, *candidate_nodes]``, matching the
    first, last and neighbor tokens of L2R's local lower-model input.  A
    candidate that is masked out produces a ``NaN`` row and column; the depot
    and current rows/columns remain valid.  No values are clipped or replaced
    by proxy distances.
    """
    matrix = _validate_cost_lookup_matrix(cost_matrix)
    num_nodes = int(matrix.shape[0])
    depot = _as_node(depot_index, "depot_index", num_nodes)
    current = _as_node(current_node, "current_node", num_nodes)
    nodes, valid = _candidate_indices_and_mask(
        candidate_nodes, mask, num_nodes
    )
    count = len(nodes)

    # Replace masked sentinel values with the depot only for safe gathering;
    # their rows/columns are overwritten with NaN below.
    safe_nodes = nodes.copy()
    safe_nodes[~valid] = depot
    indices = np.concatenate(
        (np.asarray([depot, current], dtype=np.intp), safe_nodes)
    )
    submatrix = matrix[np.ix_(indices, indices)].astype(np.float64, copy=True)

    all_valid = np.ones(2 + count, dtype=bool)
    all_valid[2:] = valid
    nan_mask = ~np.outer(all_valid, all_valid)
    submatrix[nan_mask] = np.nan
    return submatrix


class CVRPInferenceAdapter:
    """Thin wrapper around an L2R-style CVRP solver retaining original costs.

    The wrapped solver only needs a ``solve(coords, demands, capacity)``
    method.  The adapter delegates the real rollout to it, records the
    solver's public ``last_*`` diagnostics, and stores an untouched float64
    copy of the original cost matrix when one is attached.  No inference
    behavior of the wrapped solver is changed.
    """

    def __init__(self, solver: Any, original_cost_matrix: Any = None):
        self.solver = solver
        self._original_cost_matrix: np.ndarray | None = None
        self.last_routes: Any = None
        self.last_selected_sequence: Any = None
        self.last_normalized_distance: Any = None
        self.last_coordinate_scale: Any = None
        self.last_coordinate_offset: Any = None
        if original_cost_matrix is not None:
            self.set_original_cost_matrix(original_cost_matrix)

    @property
    def device(self) -> Any:
        """Device of the wrapped solver, when it exposes one."""
        return getattr(self.solver, "device", None)

    @property
    def original_cost_matrix(self) -> np.ndarray | None:
        """A copy of the retained original cost matrix, or ``None``."""
        if self._original_cost_matrix is None:
            return None
        return self._original_cost_matrix.copy()

    def set_original_cost_matrix(
        self, cost_matrix: Any, *, tolerance: float = 1e-8
    ) -> None:
        """Retain an untouched original CVRP cost matrix.

        The matrix must be finite, real, symmetric within tolerance and have a
        zero (or tolerance-sized) diagonal.  Negative and non-Euclidean costs
        are accepted and stored exactly as supplied; they are never clipped,
        shifted, or symmetrized here.
        """
        validated_tolerance = _validate_tolerance(tolerance)
        raw = _to_numpy(cost_matrix)
        _validate_cost_matrix(
            raw,
            validated_tolerance,
            allow_negative=True,
        )
        self._original_cost_matrix = np.array(raw, dtype=np.float64, copy=True)

    def clear_original_cost_matrix(self) -> None:
        """Forget the retained cost matrix."""
        self._original_cost_matrix = None

    def _require_original_cost_matrix(self) -> np.ndarray:
        if self._original_cost_matrix is None:
            raise RuntimeError(
                "No original cost matrix is attached to CVRPInferenceAdapter."
            )
        return self._original_cost_matrix

    def true_cost_row(
        self,
        current_node: int,
        candidate_nodes: Any,
        *,
        mask: Any = None,
    ) -> np.ndarray:
        """Return the true current-node cost row for the candidate order."""
        matrix = self._require_original_cost_matrix()
        return true_cost_row(
            matrix, current_node, candidate_nodes, mask=mask
        )

    def local_true_cost_submatrix(
        self,
        current_node: int,
        candidate_nodes: Any,
        *,
        depot_index: int = 0,
        mask: Any = None,
    ) -> np.ndarray:
        """Return the true ``[depot, current, candidates]`` submatrix."""
        matrix = self._require_original_cost_matrix()
        return local_true_cost_submatrix(
            matrix,
            current_node,
            candidate_nodes,
            depot_index=depot_index,
            mask=mask,
        )

    def solve(self, coords: Any, demands: Any, capacity: Any) -> Any:
        """Run the wrapped solver unchanged and record its diagnostics."""
        matrix = self._original_cost_matrix
        if matrix is not None:
            coords_array = _to_numpy(coords)
            if (
                coords_array.ndim != 2
                or coords_array.shape[1] != 2
                or coords_array.shape[0] != matrix.shape[0]
            ):
                raise ValueError(
                    "coords must have shape "
                    f"({matrix.shape[0]}, 2) to match the retained cost matrix; "
                    f"got {coords_array.shape}."
                )

        routes = self.solver.solve(coords, demands, capacity)
        self.last_routes = copy.deepcopy(routes)
        for name in (
            "last_selected_sequence",
            "last_normalized_distance",
            "last_coordinate_scale",
            "last_coordinate_offset",
        ):
            setattr(self, name, copy.deepcopy(getattr(self.solver, name, None)))
        return routes
