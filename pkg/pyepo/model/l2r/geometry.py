"""Euclidean coordinate recovery for symmetric CVRP cost matrices.

The L2R network consumes two-dimensional node coordinates. Given a cost
matrix that already represents pairwise Euclidean distances, this module
recovers coordinates with the depot at the origin via a Gram matrix
eigendecomposition. No axis is scaled independently and no absolute value is
applied to costs.
"""

from __future__ import annotations

import logging
import math
from numbers import Real
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class L2RGeometryError(ValueError):
    """Raised when a cost matrix cannot be represented in 2D geometry."""


def _validate_tolerance(tolerance: Any) -> float:
    if isinstance(tolerance, bool) or not isinstance(tolerance, Real):
        raise ValueError("tolerance must be a finite positive real number.")
    value = float(tolerance)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("tolerance must be a finite positive real number.")
    return value


def _validate_cost_matrix(
    C: Any, tolerance: float, *, allow_negative: bool = False
) -> tuple[np.ndarray, float]:
    """Validate a symmetric cost matrix and return its clean copy.

    Negative off-diagonal entries are rejected unless ``allow_negative`` is
    true. The optional mode is used by the MDS pipeline, which records and
    applies a cost shift before geometric processing; it never hides the
    original signs from the final route-cost evaluation.
    """
    try:
        array = np.asarray(C)
    except (TypeError, ValueError) as exc:
        raise L2RGeometryError("Cost matrix must be a rectangular real array.") from exc

    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise L2RGeometryError(
            f"Cost matrix must be square; got shape {array.shape}."
        )
    if array.shape[0] < 1:
        raise L2RGeometryError("Cost matrix must contain at least one node.")
    if (
        not np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.complexfloating)
    ):
        raise L2RGeometryError("Cost matrix must contain real numbers.")

    values = np.asarray(array, dtype=np.float64)
    if not np.isfinite(values).all():
        raise L2RGeometryError("Cost matrix must contain only finite values.")

    scale = float(np.max(np.abs(values)))
    entry_tolerance = tolerance * scale

    asymmetry = float(np.max(np.abs(values - values.T)))
    if asymmetry > entry_tolerance:
        raise L2RGeometryError(
            "Cost matrix must be symmetric; maximum asymmetry "
            f"{asymmetry:.6g} exceeds tolerance {entry_tolerance:.6g}."
        )

    diagonal = np.abs(np.diag(values))
    if np.any(diagonal > entry_tolerance):
        raise L2RGeometryError(
            "Cost matrix must have a zero diagonal; maximum diagonal magnitude "
            f"{float(np.max(diagonal)):.6g} exceeds tolerance {entry_tolerance:.6g}."
        )

    minimum = float(np.min(values))
    if not allow_negative and minimum < -entry_tolerance:
        raise L2RGeometryError(
            "Cost matrix must be nonnegative; negative costs are not supported. "
            f"Minimum entry {minimum:.6g}, tolerance {entry_tolerance:.6g}."
        )

    # Remove only floating-point noise covered by the relative tolerance.
    symmetric = 0.5 * (values + values.T)
    np.fill_diagonal(symmetric, 0.0)
    return symmetric, tolerance


def _pairwise_distances(coords: np.ndarray) -> np.ndarray:
    delta = coords[:, None, :] - coords[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=2))
    np.fill_diagonal(distances, 0.0)
    return distances


def cost_to_coordinates(
    C: Any,
    *,
    tolerance: float = 1e-6,
    return_error: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Recover 2D coordinates from a Euclidean CVRP cost matrix.

    Node 0 (the depot) is placed at the origin. The Gram matrix is

    ``G_ij = (C_i0**2 + C_j0**2 - C_ij**2) / 2``

    and coordinates come from its two largest nonnegative eigenvalues. A
    valid input must be a finite, symmetric, nonnegative square matrix with a
    zero diagonal (up to a relative tolerance). Matrices that are not
    Euclidean, require more than two dimensions, or cannot be reconstructed
    within ``tolerance`` raise :class:`L2RGeometryError`.

    Args:
        C: Symmetric ``(N, N)`` cost/distance matrix; node 0 is the depot.
        tolerance: Relative tolerance for entry checks and for the Frobenius
            reconstruction error.
        return_error: If ``True``, also return the relative Frobenius
            reconstruction error ``||D_hat - C||_F / ||C||_F``.

    Returns:
        ``(N, 2)`` float64 coordinates with row 0 equal to the origin, or
        ``(coords, error)`` when ``return_error=True``.

    Notes:
        The recovered coordinates are defined up to a rigid transformation
        (rotation and reflection). The relative Frobenius error is measured
        against the symmetrized, tolerance-cleaned input matrix.
    """
    tolerance = _validate_tolerance(tolerance)
    matrix, tolerance = _validate_cost_matrix(C, tolerance)
    n = matrix.shape[0]

    if n == 1:
        coords = np.zeros((1, 2), dtype=np.float64)
        error = 0.0
        logger.debug("Recovered 2D coordinates with relative Frobenius error %.3e", error)
        if return_error:
            return coords, error
        return coords

    depot_distances = matrix[:, 0]
    gram = 0.5 * (
        depot_distances[:, None] ** 2
        + depot_distances[None, :] ** 2
        - matrix**2
    )
    # Enforce exact symmetry before calling eigh (the input is symmetric up to
    # the validated tolerance).
    gram = 0.5 * (gram + gram.T)

    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    eigen_scale = float(np.max(np.abs(eigenvalues)))
    eigen_tolerance = tolerance * eigen_scale

    if np.any(eigenvalues < -eigen_tolerance):
        minimum_eigenvalue = float(np.min(eigenvalues))
        raise L2RGeometryError(
            "Cost matrix is not Euclidean: its Gram matrix has a significantly "
            f"negative eigenvalue ({minimum_eigenvalue:.6g}, tolerance "
            f"{eigen_tolerance:.6g}); this cost structure is not supported."
        )

    significant = eigenvalues > eigen_tolerance
    if np.any(significant[2:]):
        rank = int(np.sum(significant))
        raise L2RGeometryError(
            "Cost matrix is not representable in 2D: its Gram matrix requires "
            f"{rank} dimensions (eigenvalues {eigenvalues[:rank].tolist()}). "
            "The L2R V0.1 interface supports 2D coordinates only."
        )

    coords = np.zeros((n, 2), dtype=np.float64)
    for axis in range(min(2, n)):
        eigenvalue = float(eigenvalues[axis])
        if eigenvalue > 0.0:
            coords[:, axis] = eigenvectors[:, axis] * math.sqrt(eigenvalue)

    # Translation only; distances are invariant. The depot is fixed at origin.
    coords -= coords[0]
    coords[0] = 0.0

    if not np.isfinite(coords).all():
        raise L2RGeometryError("Coordinate recovery produced non-finite values.")

    reconstructed = _pairwise_distances(coords)
    reference_norm = float(np.linalg.norm(matrix, ord="fro"))
    residual_norm = float(np.linalg.norm(reconstructed - matrix, ord="fro"))
    if reference_norm > 0.0:
        relative_error = residual_norm / reference_norm
    else:
        relative_error = residual_norm
    if not math.isfinite(relative_error):
        raise L2RGeometryError("Coordinate recovery produced a non-finite reconstruction error.")
    if relative_error > tolerance:
        raise L2RGeometryError(
            "Cost matrix cannot be embedded in two dimensions within tolerance: "
            f"relative Frobenius reconstruction error {relative_error:.6g} exceeds "
            f"tolerance {tolerance:.6g}. This cost structure is not supported."
        )

    logger.debug(
        "Recovered %d 2D coordinates; relative Frobenius error %.3e",
        n,
        relative_error,
    )
    if return_error:
        return coords, relative_error
    return coords
