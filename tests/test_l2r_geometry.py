import numpy as np
import pytest

from pyepo.model.l2r import L2RGeometryError, cost_to_coordinates


def pairwise(coords):
    coords = np.asarray(coords, dtype=float)
    delta = coords[:, None, :] - coords[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=2))
    np.fill_diagonal(distances, 0.0)
    return distances


def test_known_triangle_is_recovered_up_to_distance_equivalence():
    coords = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
    matrix = pairwise(coords)
    recovered, error = cost_to_coordinates(matrix, return_error=True)
    assert recovered.shape == (3, 2)
    assert np.allclose(recovered[0], [0.0, 0.0], atol=1e-12)
    assert np.allclose(pairwise(recovered), matrix, atol=1e-12)
    assert error <= 1e-12


def test_random_2d_coordinates_recovered_from_distance_matrix():
    for seed in (0, 7, 2026):
        coords = np.random.default_rng(seed).normal(size=(25, 2))
        matrix = pairwise(coords)
        recovered, error = cost_to_coordinates(matrix, return_error=True)
        assert recovered.shape == coords.shape
        assert np.allclose(recovered[0], 0.0, atol=1e-12)
        assert np.allclose(pairwise(recovered), matrix, atol=1e-9)
        assert error < 1e-9


def test_collinear_nodes_are_recovered_in_two_dimensions():
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [2.5, 0.0], [-0.5, 0.0]])
    matrix = pairwise(coords)
    recovered, error = cost_to_coordinates(matrix, return_error=True)
    assert np.allclose(pairwise(recovered), matrix, atol=1e-12)
    assert error <= 1e-12


def test_duplicate_coordinates_are_preserved():
    coords = np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
    matrix = pairwise(coords)
    recovered, error = cost_to_coordinates(matrix, return_error=True)
    assert np.allclose(pairwise(recovered), matrix, atol=1e-12)
    assert error <= 1e-12
    assert np.allclose(recovered[1], recovered[2], atol=1e-12)


def test_all_zero_cost_is_supported_without_nan():
    matrix = np.zeros((4, 4))
    recovered, error = cost_to_coordinates(matrix, return_error=True)
    assert recovered.shape == (4, 2)
    assert np.isfinite(recovered).all()
    assert np.allclose(recovered, 0.0)
    assert error == 0.0


def test_uniform_scaling_of_distance_matrix_is_preserved():
    coords = np.random.default_rng(3).normal(size=(10, 2))
    matrix = 7.5 * pairwise(coords)
    recovered, error = cost_to_coordinates(matrix, return_error=True)
    assert np.allclose(pairwise(recovered), matrix, rtol=1e-10, atol=1e-10)
    assert error < 1e-10


def test_small_relative_floating_point_noise_is_tolerated():
    coords = np.random.default_rng(4).normal(size=(6, 2))
    matrix = pairwise(coords)
    matrix[0, 1] += 1e-10
    matrix[1, 0] += 1e-10
    recovered, error = cost_to_coordinates(matrix, return_error=True)
    assert np.allclose(pairwise(recovered), matrix, atol=1e-7)
    assert error <= 1e-6


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[0.0, 1.0], [2.0, 0.0]]),                    # asymmetric
        np.array([[0.0, -1.0], [-1.0, 0.0]]),                 # negative
        np.array([[1.0, 2.0], [2.0, 0.0]]),                   # nonzero diagonal
        np.array([[0.0, np.nan], [np.nan, 0.0]]),             # NaN
        np.array([[0.0, np.inf], [np.inf, 0.0]]),             # Inf
        np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0]]),         # non-square
        np.array([[0.0 + 0.0j, 1.0], [1.0, 0.0]]),            # complex
        np.zeros((1, 1, 1)),                                  # wrong rank
    ],
)
def test_invalid_cost_matrices_are_rejected(matrix):
    with pytest.raises(L2RGeometryError):
        cost_to_coordinates(matrix)


@pytest.mark.parametrize("tolerance", [0.0, -1e-6, np.nan, np.inf, True, "1e-6"])
def test_invalid_tolerance_is_rejected(tolerance):
    with pytest.raises(ValueError, match="tolerance"):
        cost_to_coordinates(np.zeros((2, 2)), tolerance=tolerance)


def test_triangle_violation_is_reported_as_not_euclidean():
    # Distances 1, 1, 3 violate the triangle inequality.
    matrix = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 3.0], [1.0, 3.0, 0.0]])
    with pytest.raises(L2RGeometryError, match="not Euclidean"):
        cost_to_coordinates(matrix)


def test_three_dimensional_distances_are_rejected():
    coords = np.random.default_rng(5).normal(size=(8, 3))
    matrix = pairwise(coords)
    with pytest.raises(L2RGeometryError, match="not representable in 2D"):
        cost_to_coordinates(matrix)


def test_four_dimensional_simplex_distance_matrix_is_rejected():
    # Five equidistant points need four dimensions; the off-diagonal is 1.
    matrix = np.ones((5, 5)) - np.eye(5)
    with pytest.raises(L2RGeometryError, match="not representable in 2D"):
        cost_to_coordinates(matrix)


def test_obviously_asymmetric_matrix_is_not_silently_symmetrized():
    matrix = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [4.0, 3.0, 0.0]])
    with pytest.raises(L2RGeometryError, match="symmetric"):
        cost_to_coordinates(matrix)
