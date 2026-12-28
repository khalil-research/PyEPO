import sys
from pathlib import Path

import numpy as np
import pytest

import pyepo.model as pyepo_model
from pyepo.model import l2r, predefined, vrpModel
from pyepo.model.l2r import (
    L2RGeometryError,
    L2RSolutionError,
    L2RVRPModel,
    cost_to_coordinates,
)

PYEPO_ROOT = Path(__file__).resolve().parents[1]
_EXTERNAL_L2R_ROOT = PYEPO_ROOT.parent / "L2R"
L2R_ROOT = (
    _EXTERNAL_L2R_ROOT
    if (_EXTERNAL_L2R_ROOT / "pretrained").is_dir()
    else PYEPO_ROOT / "L2R"
)
CHECKPOINT = L2R_ROOT / "pretrained" / "cvrp_best.pt"


def pairwise(coords):
    coords = np.asarray(coords, dtype=float)
    delta = coords[:, None, :] - coords[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=2))
    np.fill_diagonal(distances, 0.0)
    return distances


def cost_vector(coords):
    distances = pairwise(coords)
    upper = np.triu_indices(len(coords), k=1)
    return distances[upper]


def symmetric_cost_matrix(c, num_nodes):
    matrix = np.zeros((num_nodes, num_nodes))
    upper = np.triu_indices(num_nodes, k=1)
    matrix[upper] = c
    matrix = matrix + matrix.T
    return matrix


def official_instance(seed=7, n=20):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 1.0, size=(n, 2))
    demands = rng.integers(1, 10, size=n - 1)
    return coords, demands


def new_model(demands, capacity=50, num_vehicle=10, **kwargs):
    return L2RVRPModel(
        num_nodes=len(demands) + 1,
        demands=demands,
        capacity=capacity,
        num_vehicle=num_vehicle,
        **kwargs,
    )


def assert_cvrp_feasible(model, routes, x):
    assert len(routes) <= model.num_vehicle
    visited = []
    for route in routes:
        assert route[0] == 0 and route[-1] == 0
        assert 0 not in route[1:-1]
        customers = route[1:-1]
        assert len(customers) >= 2, "single-customer routes are forbidden"
        assert len(set(customers)) == len(customers)
        load = sum(float(model.demands[customer - 1]) for customer in customers)
        assert load <= model.capacity + 1e-9
        visited.extend(customers)
    assert sorted(visited) == list(range(1, model.num_nodes))
    assert x.shape == (model.num_cost,)
    assert np.all((x == 0.0) | (x == 1.0))
    expected = np.zeros(model.num_cost)
    for route in routes:
        for i, j in zip(route[:-1], route[1:]):
            expected[model.edge_index[(min(i, j), max(i, j))]] += 1.0
    assert np.array_equal(x, expected)


class PresetRouteModel(L2RVRPModel):
    """Preserves the earlier preset-route adapter test without a checkpoint."""

    def _run_l2r(self):
        return [[0, 1, 2, 0], [0, 3, 4, 0]]


# --- Task A: coordinate recovery from a known geometry -------------------


def test_a_coordinate_recovery_preserves_pairwise_distances():
    coords = np.array(
        [[0.0, 0.0], [2.0, 1.0], [-1.0, 3.0], [4.0, -2.0], [0.5, 0.5]]
    )
    matrix = pairwise(coords)
    recovered, error = cost_to_coordinates(matrix, return_error=True)
    assert recovered.shape == coords.shape
    assert np.allclose(recovered[0], 0.0, atol=1e-12)
    # Compare distance matrices, not coordinates: rotation/reflection is free.
    assert np.allclose(pairwise(recovered), matrix, atol=1e-10)
    assert error < 1e-10


# --- Task B: real PyEPO setObj -> solve with the real L2R checkpoint ----


def test_b_real_l2r_solve_is_feasible_and_binary():
    assert CHECKPOINT.is_file(), f"missing L2R checkpoint: {CHECKPOINT}"
    coords, demands = official_instance(seed=7)
    model = new_model(demands, l2r_path=L2R_ROOT)
    c = cost_vector(coords)
    model.setObj(c)

    x, obj = model.solve()

    assert model._solver is not None
    assert type(model._solver).__module__ == "inference"
    assert type(model._solver).__name__ == "L2RSolver"
    routes = model.last_routes
    assert isinstance(routes, list) and routes
    assert_cvrp_feasible(model, routes, x)
    assert model.last_coordinate_source == "cost_reconstruction"
    assert model.last_reconstruction_error <= 1e-6
    assert np.allclose(pairwise(model.last_coords), model.C, atol=1e-5)
    assert obj == pytest.approx(float(c @ x), rel=1e-12, abs=1e-12)


# --- Task C: dynamic costs on the same model ----------------------------


def test_c_dynamic_costs_use_current_coordinates_and_change_solution():
    _, demands = official_instance(seed=7)
    coords1 = np.random.default_rng(2).uniform(0.0, 1.0, size=(20, 2))
    coords2 = np.random.default_rng(15).uniform(0.0, 1.0, size=(20, 2))
    c1 = cost_vector(coords1)
    c2 = cost_vector(coords2)
    assert not np.allclose(c1, c2)

    model = new_model(demands, l2r_path=L2R_ROOT)
    model.setObj(c1)
    x1, obj1 = model.solve()
    first_solver = model._solver
    used1 = model.last_coords.copy()
    assert model.last_coordinate_source == "cost_reconstruction"
    assert np.allclose(pairwise(used1), symmetric_cost_matrix(c1, model.num_nodes), atol=1e-5)

    model.setObj(c2)
    x2, obj2 = model.solve()
    used2 = model.last_coords.copy()

    assert model._solver is first_solver, "checkpoint/weights must be loaded once"
    assert model.last_coordinate_source == "cost_reconstruction"
    assert not np.allclose(pairwise(used1), pairwise(used2), atol=1e-5)
    assert np.allclose(pairwise(used2), symmetric_cost_matrix(c2, model.num_nodes), atol=1e-5)
    assert not np.array_equal(x1, x2)
    assert obj1 == pytest.approx(float(c1 @ x1), rel=1e-12, abs=1e-12)
    assert obj2 == pytest.approx(float(c2 @ x2), rel=1e-12, abs=1e-12)
    assert_cvrp_feasible(model, model.last_routes, x2)
    assert x1.shape == x2.shape == (model.num_cost,)


# --- Task D: unsupported cost structures --------------------------------


def test_d_negative_costs_are_unsupported():
    model = new_model([1, 1, 1, 1], capacity=4, num_vehicle=2)
    model.setObj(-np.arange(1, 11, dtype=float))
    with pytest.raises(L2RGeometryError, match="nonnegative|negative"):
        model.solve()
    assert model._solver is None


def test_d_triangle_violation_is_unsupported():
    model = new_model([1, 1], capacity=5, num_vehicle=2)
    # edges: (0,1), (0,2), (1,2); distances 1, 1, 3 violate the triangle inequality
    model.setObj(np.array([1.0, 1.0, 3.0]))
    with pytest.raises(L2RGeometryError, match="not Euclidean"):
        model.solve()


def test_d_three_dimensional_distances_are_unsupported():
    coords_3d = np.random.default_rng(12).normal(size=(8, 3))
    model = new_model(np.ones(7, dtype=int), capacity=10, num_vehicle=3)
    model.setObj(cost_vector(coords_3d))
    with pytest.raises(L2RGeometryError, match="not representable in 2D"):
        model.solve()
    assert model._solver is None


def test_d_fixed_coords_accept_uniform_positive_scale():
    coords = np.random.default_rng(13).uniform(size=(6, 2))
    matrix = pairwise(coords)
    model = new_model(
        [1, 1, 1, 1, 1],
        capacity=5,
        num_vehicle=3,
        l2r_path=L2R_ROOT,
        coords=coords,
    )
    model.setObj(3.5 * cost_vector(coords))
    used, source, error, fixed_error = model._resolve_coordinates()
    assert source == "fixed"
    assert np.allclose(used, coords, atol=1e-12)
    assert fixed_error <= 1e-6
    assert error <= 1e-6


def test_d_incompatible_fixed_coords_fall_back_to_current_cost_recovery():
    coords_fixed = np.random.default_rng(14).uniform(size=(6, 2))
    coords_cost = np.random.default_rng(15).uniform(size=(6, 2))
    model = new_model(
        [1, 1, 1, 1, 1],
        capacity=5,
        num_vehicle=3,
        l2r_path=L2R_ROOT,
        coords=coords_fixed,
    )
    model.setObj(cost_vector(coords_cost))
    used, source, error, fixed_error = model._resolve_coordinates()
    assert source == "cost_reconstruction"
    assert fixed_error is not None and fixed_error > 1e-6
    assert error <= 1e-6
    assert np.allclose(pairwise(used), model.C, atol=1e-5)
    assert not np.allclose(used, coords_fixed)


def test_d_invalid_fixed_coords_are_rejected():
    with pytest.raises(ValueError, match="shape"):
        new_model([1, 1, 1, 1], coords=np.zeros((4, 2)))
    with pytest.raises(ValueError, match="finite"):
        new_model([1, 1, 1, 1], coords=np.full((5, 2), np.nan))


# --- Task E: invalid L2R routes must never become an x -------------------


@pytest.mark.parametrize(
    "num_nodes, demands, capacity, num_vehicle, routes, pattern",
    [
        (
            5,
            [1, 1, 1, 1],
            4,
            2,
            [[0, 1, 0], [0, 2, 3, 4, 0]],
            "single-customer",
        ),
        (
            5,
            [3, 3, 1, 1],
            5,
            2,
            [[0, 1, 2, 0], [0, 3, 4, 0]],
            "capacity",
        ),
        (
            5,
            [1, 1, 1, 1],
            4,
            1,
            [[0, 1, 2, 0], [0, 3, 4, 0]],
            "Too many vehicles",
        ),
        (
            5,
            [1, 1, 1, 1],
            4,
            2,
            [[0, 1, 1, 2, 0], [0, 3, 4, 0]],
            "more than once",
        ),
        (
            6,
            [1, 1, 1, 1, 1],
            4,
            2,
            [[0, 1, 2, 0], [0, 3, 4, 0]],
            "Every customer",
        ),
        (
            5,
            [1, 1, 1, 1],
            4,
            2,
            [[1, 2, 0], [0, 3, 4, 0]],
            "start and end at depot",
        ),
    ],
)
def test_e_routes_to_x_rejects_invalid_routes(
    num_nodes, demands, capacity, num_vehicle, routes, pattern
):
    model = new_model(demands, capacity=capacity, num_vehicle=num_vehicle)
    with pytest.raises(ValueError, match=pattern):
        model.routes_to_x(routes)


@pytest.mark.parametrize(
    "demands, capacity, num_vehicle, routes",
    [
        ([1, 1, 1, 1], 4, 2, [[0, 1, 0], [0, 2, 3, 4, 0]]),
        ([3, 3, 1, 1], 5, 2, [[0, 1, 2, 0], [0, 3, 4, 0]]),
        ([1, 1, 1, 1], 4, 2, [[0, 1, 1, 2, 0], [0, 3, 4, 0]]),
    ],
)
def test_e_solve_raises_solution_error_not_infeasible_claim(
    monkeypatch, demands, capacity, num_vehicle, routes
):
    model = new_model(demands, capacity=capacity, num_vehicle=num_vehicle)
    model.setObj(np.arange(1, model.num_cost + 1, dtype=float))
    monkeypatch.setattr(model, "_run_l2r", lambda: routes)
    with pytest.raises(L2RSolutionError, match="heuristic solver failure") as excinfo:
        model.solve()
    assert "does not imply" in str(excinfo.value)


# --- Existing adapter contract, config and import isolation --------------


def test_existing_preset_route_adapter_contract_is_preserved():
    model = PresetRouteModel(
        num_nodes=5,
        demands=[2, 2, 2, 2],
        capacity=4,
        num_vehicle=2,
    )
    c = np.arange(1, 11, dtype=float)
    model.setObj(c)
    x, obj = model.solve()
    assert x.shape == (10,)
    assert x.sum() == 6
    assert np.isclose(obj, 25.0)
    assert x.tolist() == [1, 1, 1, 1, 1, 0, 0, 0, 0, 1]


def test_preset_adapter_copy_and_rebuild_contract():
    model = PresetRouteModel(
        num_nodes=5,
        demands=[2, 2, 2, 2],
        capacity=4,
        num_vehicle=2,
    )
    c = np.arange(1, 11, dtype=float)
    model.setObj(c)
    copied = model.copy()
    assert isinstance(copied, PresetRouteModel)
    assert np.array_equal(copied.c, c)
    x, obj = copied.solve()
    assert np.isclose(obj, 25.0)
    rebuilt = model.rebuild()
    assert isinstance(rebuilt, PresetRouteModel)
    rebuilt.setObj(c)
    x2, obj2 = rebuilt.solve()
    assert np.isclose(obj2, 25.0)
    assert np.array_equal(x, x2)


def test_config_captures_l2r_options_and_is_rebuildable():
    demands = [1, 2, 1, 2]
    coords = np.array(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 2.0]]
    )
    model = L2RVRPModel(
        num_nodes=5,
        demands=demands,
        capacity=4,
        num_vehicle=2,
        l2r_path=L2R_ROOT,
        checkpoint_path=CHECKPOINT,
        device="cpu",
        coords=coords,
    )
    model.setObj(cost_vector(coords))
    config = model.get_config()
    assert config["l2r_path"] == L2R_ROOT
    assert config["checkpoint_path"] == CHECKPOINT
    assert config["device"] == "cpu"
    assert np.allclose(config["coords"], coords)
    rebuilt = model.rebuild()
    assert isinstance(rebuilt, L2RVRPModel)
    assert rebuilt.get_config()["num_nodes"] == 5
    assert rebuilt.get_config()["capacity"] == 4
    assert rebuilt._solver is None
    copied = model.copy()
    assert isinstance(copied, L2RVRPModel)
    assert np.array_equal(copied.c, model.c)
    assert np.allclose(copied._fixed_coords, coords)
    assert model.to_spec().validate_serializable() is None


def test_default_l2r_and_checkpoint_discovery():
    _, demands = official_instance(seed=7)
    model = new_model(demands)
    assert model._resolve_l2r_root() == L2R_ROOT.resolve()
    assert model._resolve_checkpoint_path(L2R_ROOT) == CHECKPOINT.resolve()


def test_l2r_generic_module_names_do_not_leak_after_real_solve():
    coords, demands = official_instance(seed=7)
    model = new_model(demands, l2r_path=L2R_ROOT)
    model.setObj(cost_vector(coords))
    model.solve()
    assert "inference" not in sys.modules
    for name in ("env", "model", "problem"):
        module = sys.modules.get(name)
        if module is not None:
            assert "L2R" not in str(getattr(module, "__file__", ""))
    import pyepo.model as pyepo_model

    assert pyepo_model.__name__ == "pyepo.model"


def test_zero_cost_is_rejected_cleanly_by_l2r_without_nan():
    _, demands = official_instance(seed=7)
    model = new_model(demands)
    model.setObj(np.zeros(model.num_cost))
    with pytest.raises(L2RSolutionError, match="does not imply"):
        model.solve()
    assert model.last_reconstruction_error == 0.0
    assert model.last_coords is not None
    assert np.isfinite(model.last_coords).all()
    assert np.all(model.last_coords == 0.0)
    assert model.last_routes is not None


# --- Task F: registered PyEPO factory backend ---------------------------


def test_f_l2r_backend_is_public_and_factory_solves_real_cvrp20():
    assert "l2r" in pyepo_model.__all__
    assert pyepo_model.l2r is l2r
    assert l2r.L2RVRPModel is L2RVRPModel
    assert pyepo_model.vrpModel is vrpModel
    assert "l2r" in predefined._BACKENDS

    coords, demands = official_instance(seed=7, n=21)
    assert demands.shape == (20,)
    model = vrpModel(
        21,
        demands,
        capacity=50,
        num_vehicle=5,
        backend="l2r",
        checkpoint_path=CHECKPOINT,
    )
    assert isinstance(model, L2RVRPModel)
    assert isinstance(model, pyepo_model.opt.optModel)
    assert model.num_nodes == 21
    assert model.num_cost == 210
    assert model.get_config()["num_vehicle"] == 5

    c = cost_vector(coords)
    model.setObj(c)
    x, obj = model.solve()

    assert x.shape == (model.num_cost,)
    assert np.all((x == 0.0) | (x == 1.0))
    assert obj == pytest.approx(float(c @ x), rel=1e-12, abs=1e-12)
    routes = model.last_routes
    assert 1 <= len(routes) <= model.num_vehicle
    assert_cvrp_feasible(model, routes, x)
    assert model.last_coordinate_source == "cost_reconstruction"
    assert model.last_reconstruction_error <= 1e-6
    assert np.allclose(
        pairwise(model.last_coords),
        symmetric_cost_matrix(c, 21),
        atol=1e-5,
    )
    assert type(model._solver).__module__ == "inference"
    assert type(model._solver).__name__ == "L2RSolver"


def test_f_l2r_factory_forwards_options_and_formulation():
    _, demands = official_instance(seed=7, n=21)
    coords = np.random.default_rng(0).uniform(size=(21, 2))
    model = vrpModel(
        21,
        demands,
        50,
        5,
        backend="l2r",
        formulation="L2R",
        checkpoint_path=str(CHECKPOINT),
        l2r_path=str(L2R_ROOT),
        device="cpu",
        coords=coords,
    )
    assert isinstance(model, L2RVRPModel)
    config = model.get_config()
    assert config["checkpoint_path"] == str(CHECKPOINT)
    assert config["l2r_path"] == str(L2R_ROOT)
    assert config["device"] == "cpu"
    assert np.allclose(config["coords"], coords)

    default_formulation = vrpModel(
        21,
        demands,
        50,
        5,
        backend="l2r",
        checkpoint_path=CHECKPOINT,
    )
    assert isinstance(default_formulation, L2RVRPModel)
    assert default_formulation.to_spec().validate_serializable() is None
    rebuilt = model.rebuild()
    assert isinstance(rebuilt, L2RVRPModel)
    assert np.allclose(rebuilt._fixed_coords, coords)


def test_f_l2r_backend_rejects_unknown_or_unavailable_requests():
    _, demands = official_instance(seed=7, n=21)
    with pytest.raises(ValueError, match="unknown VRP formulation"):
        vrpModel(21, demands, 50, 5, backend="l2r", formulation="MTZ")
    with pytest.raises(ValueError, match="unknown VRP formulation"):
        vrpModel(21, demands, 50, 5, backend="l2r", formulation="XYZ")
    with pytest.raises(ValueError, match="unknown backend"):
        vrpModel(21, demands, 50, 5, backend="nope")
    with pytest.raises(ValueError, match="not available"):
        predefined.shortestPathModel((5, 5), backend="l2r")
    with pytest.raises(ValueError, match="not available"):
        predefined.knapsackModel(np.ones((1, 3)), [5], backend="l2r")
