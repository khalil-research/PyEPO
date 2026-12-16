"""Classical MDS and uniform-stress refinement for CVRP cost matrices.

Unlike :mod:`pyepo.model.l2r.geometry`, this module does not require a cost
matrix to be exactly Euclidean in 2D. It first obtains 2D coordinates by
Classical MDS and then minimizes the uniform squared distance error (stress).
A non-Euclidean input matrix can therefore only be represented approximately;
the refinement never changes the original cost values used to evaluate a
route.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .geometry import _validate_cost_matrix, _validate_tolerance

__all__ = [
    "StressResult",
    "classical_mds",
    "refine_stress",
    "stress",
    "stress_gradient",
]


@dataclass(frozen=True)
class StressResult:
    """Result of :func:`refine_stress`.

    ``coords`` are the best coordinates found (never worse than the input
    coordinates). ``initial_stress`` and ``final_stress`` use the objective in
    :func:`stress`; ``skipped`` is ``True`` when the initial coordinates were
    already numerically exact and no optimization was run.
    """

    coords: np.ndarray
    initial_stress: float
    final_stress: float
    n_iterations: int
    n_evaluations: int
    skipped: bool
    success: bool
    message: str


def _validated_matrix(
    C: Any, tolerance: float, *, allow_negative: bool = False
) -> np.ndarray:
    """Validate an input cost matrix without requiring Euclidean geometry.

    When ``allow_negative`` is false (the default for the pure MDS/stress
    functions), negative entries are rejected. The pipeline validates the
    original costs with ``allow_negative=True`` and then performs an explicit,
    recorded shift for the geometric stage; it never clips negative values
    silently.
    """
    matrix, _ = _validate_cost_matrix(C, tolerance, allow_negative=allow_negative)
    if not allow_negative:
        # Only floating-point noise covered by the validation tolerance can be
        # negative here. Remove that noise; never take absolute values of costs.
        matrix = np.where(matrix < 0.0, 0.0, matrix)
    matrix = 0.5 * (matrix + matrix.T)
    np.fill_diagonal(matrix, 0.0)
    return np.asarray(matrix, dtype=np.float64)


def _pairwise_distances(coords: np.ndarray) -> np.ndarray:
    delta = coords[:, None, :] - coords[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=2))
    np.fill_diagonal(distances, 0.0)
    return distances


def _validate_coords(coords: Any, num_nodes: int) -> np.ndarray:
    try:
        array = np.asarray(coords)
    except (TypeError, ValueError) as exc:
        raise ValueError("Coordinates must be a finite real array of shape (n, 2).") from exc
    if array.shape != (num_nodes, 2):
        raise ValueError(f"Coordinates must have shape ({num_nodes}, 2), got {array.shape}.")
    if (
        not np.issubdtype(array.dtype, np.number)
        or np.issubdtype(array.dtype, np.complexfloating)
    ):
        raise ValueError("Coordinates must contain finite real numbers.")
    values = np.asarray(array, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Coordinates must contain only finite values.")
    return values.copy()


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Integral, np.integer)):
        raise ValueError(f"{name} must be a positive integer.")
    integer = int(value)
    if integer <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return integer


def _mds_embedding(
    C: Any, tolerance: float = 1e-8, *, allow_negative: bool = False
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute Classical MDS coordinates and classify the double-centred spectrum.

    The classification records which branch of the pipeline the matrix takes:

    * ``psd`` and at most two positive eigendirections: exact 2D recovery;
    * ``psd`` with more than two positive eigendirections: 2D spectral truncation;
    * not PSD: positive-spectrum truncation (negative eigendirections are not
      used to define the proxy coordinates).

    ``rank`` is the number of eigenvalues above the relative tolerance. For a
    non-PSD matrix these are specifically its positive spectral directions.
    """
    tolerance = _validate_tolerance(tolerance)
    matrix = _validated_matrix(C, tolerance, allow_negative=allow_negative)
    n = matrix.shape[0]
    if n == 1:
        return np.zeros((1, 2), dtype=np.float64), {
            "is_psd": True,
            "rank": 0,
            "mds_kind": "exact_rank_le_2",
            "eigenvalues": np.zeros(0, dtype=np.float64),
        }

    squared = matrix * matrix
    centering = np.eye(n, dtype=np.float64) - np.ones((n, n), dtype=np.float64) / n
    gram = -0.5 * (centering @ squared @ centering)
    gram = 0.5 * (gram + gram.T)

    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    eigen_scale = float(np.max(np.abs(eigenvalues)))
    eigen_tolerance = tolerance * eigen_scale
    positive = eigenvalues > eigen_tolerance
    rank = int(np.sum(positive))
    is_psd = bool(np.all(eigenvalues >= -eigen_tolerance))
    if is_psd and rank <= 2:
        mds_kind = "exact_rank_le_2"
    elif is_psd:
        mds_kind = "psd_rank_gt_2"
    else:
        mds_kind = "non_psd_positive_truncation"

    coords = np.zeros((n, 2), dtype=np.float64)
    for axis in range(min(2, rank)):
        coords[:, axis] = eigenvectors[:, axis] * math.sqrt(float(eigenvalues[axis]))
    if not np.isfinite(coords).all():
        raise ValueError("Classical MDS produced non-finite coordinates.")
    return coords, {
        "is_psd": is_psd,
        "rank": rank,
        "mds_kind": mds_kind,
        "eigenvalues": eigenvalues.copy(),
    }


def classical_mds(C: Any, *, tolerance: float = 1e-8) -> np.ndarray:
    """Return 2D coordinates from a Classical MDS embedding of ``C``.

    The input is a finite, nonnegative, symmetric ``(n, n)`` matrix with zero
    diagonal. Node indices are preserved: row ``i`` of the result corresponds
    to node ``i``. The input array is copied and never modified.

    With ``D = C * C``, the double-centred matrix is ``B = -H D H / 2`` where
    ``H = I - 11^T / n``. After ``B = Q diag(lambda) Q^T``, the first two
    positive eigendirections are scaled by ``sqrt(lambda)``:

    ``X0 = Q[:, :2] diag(sqrt(lambda[:2]))``.

    Missing directions are padded with zero columns. Non-PSD Gram matrices and
    matrices requiring more than two dimensions are approximated by keeping
    the two largest positive eigendirections (2D spectral truncation). Those
    coordinates are a proxy for the original costs, not an exact embedding.
    Only invalid input matrices raise an error.
    """
    coords, _ = _mds_embedding(C, tolerance=tolerance)
    return coords


def stress(C: Any, X: Any, *, tolerance: float = 1e-8) -> float:
    """Evaluate ``sum_{i<j} (||x_i - x_j||_2 - C_ij)^2``."""
    tolerance = _validate_tolerance(tolerance)
    matrix = _validated_matrix(C, tolerance)
    coords = _validate_coords(X, matrix.shape[0])
    distances = _pairwise_distances(coords)
    residuals = distances - matrix
    upper = np.triu_indices(matrix.shape[0], k=1)
    value = float(np.sum(residuals[upper] ** 2))
    if not math.isfinite(value):
        raise ValueError("Stress is not finite.")
    return value


def stress_gradient(C: Any, X: Any, *, tolerance: float = 1e-8) -> np.ndarray:
    """Evaluate the analytic gradient of :func:`stress` with respect to ``X``.

    For ``d_ij = ||x_i - x_j||_2``,

    ``dL/dx_i = 2 * sum_{j != i} (1 - C_ij / d_ij) (x_i - x_j)``.

    If two points coincide (``d_ij == 0``), the corresponding distance term is
    not differentiable. This implementation uses the zero subgradient for that
    pair, so the returned gradient is always finite and never divides by zero.
    """
    tolerance = _validate_tolerance(tolerance)
    matrix = _validated_matrix(C, tolerance)
    coords = _validate_coords(X, matrix.shape[0])

    difference = coords[:, None, :] - coords[None, :, :]
    distances = np.sqrt(np.sum(difference * difference, axis=2))
    np.fill_diagonal(distances, 0.0)

    ratio = np.zeros_like(distances)
    nonzero = distances > 0.0
    np.divide(matrix, distances, out=ratio, where=nonzero)

    weights = 1.0 - ratio
    np.fill_diagonal(weights, 0.0)
    gradient = 2.0 * np.einsum("ij,ijk->ik", weights, difference)
    if not np.isfinite(gradient).all():
        raise ValueError("Stress gradient is not finite.")
    return gradient


def _max_distance_residual(matrix: np.ndarray, coords: np.ndarray) -> float:
    distances = _pairwise_distances(coords)
    upper = np.triu_indices(matrix.shape[0], k=1)
    return float(np.max(np.abs(distances[upper] - matrix[upper])))


def refine_stress(
    C: Any,
    X0: Any,
    *,
    max_iter: int = 500,
    tolerance: float = 1e-9,
    skip_tolerance: float = 1e-10,
    validation_tolerance: float = 1e-8,
) -> StressResult:
    """Minimize uniform stress from the Classical MDS coordinates ``X0``.

    Args:
        C: Valid cost/distance matrix, shape ``(n, n)``.
        X0: Initial coordinates, shape ``(n, 2)``.
        max_iter: Maximum number of L-BFGS-B iterations.
        tolerance: Convergence tolerance passed to L-BFGS-B as both ``ftol``
            and ``gtol``.
        skip_tolerance: Relative maximum pairwise distance residual below
            which the initial coordinates count as numerically exact and the
            optimizer is skipped.
        validation_tolerance: Relative tolerance for validating ``C``.

    The best evaluated coordinates are kept; the returned final stress is
    never larger than the initial stress. L-BFGS-B optimization is used, and
    the input arrays are never modified.
    """
    max_iter = _positive_int(max_iter, "max_iter")
    tolerance = _validate_tolerance(tolerance)
    skip_tolerance = _validate_tolerance(skip_tolerance)
    validation_tolerance = _validate_tolerance(validation_tolerance)
    matrix = _validated_matrix(C, validation_tolerance)
    n = matrix.shape[0]
    initial_coords = _validate_coords(X0, n)

    initial_stress = stress(matrix, initial_coords, tolerance=validation_tolerance)
    matrix_scale = float(np.max(np.abs(matrix)))
    exact = matrix_scale == 0.0 or (
        _max_distance_residual(matrix, initial_coords)
        <= skip_tolerance * matrix_scale
    )
    if exact:
        return StressResult(
            coords=initial_coords.copy(),
            initial_stress=initial_stress,
            final_stress=initial_stress,
            n_iterations=0,
            n_evaluations=1,
            skipped=True,
            success=True,
            message="Initial coordinates are numerically exact; stress refinement skipped.",
        )

    best_coords = initial_coords.copy()
    best_stress = initial_stress

    def objective(flat_coords: np.ndarray) -> float:
        nonlocal best_coords, best_stress
        candidate = flat_coords.reshape(n, 2)
        value = stress(matrix, candidate, tolerance=validation_tolerance)
        if value < best_stress:
            best_stress = value
            best_coords = candidate.copy()
        return value

    def jacobian(flat_coords: np.ndarray) -> np.ndarray:
        candidate = flat_coords.reshape(n, 2)
        return stress_gradient(matrix, candidate, tolerance=validation_tolerance).ravel()

    result = minimize(
        objective,
        initial_coords.ravel(),
        method="L-BFGS-B",
        jac=jacobian,
        options={
            "maxiter": max_iter,
            "maxfun": max_iter * 20,
            "ftol": tolerance,
            "gtol": tolerance,
        },
    )

    candidate = np.asarray(result.x, dtype=np.float64).reshape(n, 2)
    candidate_stress = stress(matrix, candidate, tolerance=validation_tolerance)
    if candidate_stress < best_stress:
        best_stress = candidate_stress
        best_coords = candidate.copy()

    return StressResult(
        coords=best_coords,
        initial_stress=initial_stress,
        final_stress=best_stress,
        n_iterations=int(getattr(result, "nit", 0)),
        n_evaluations=int(getattr(result, "nfev", 0)),
        skipped=False,
        success=bool(result.success),
        message=str(result.message),
    )
