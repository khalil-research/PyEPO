"""Regression tests for consistent objective units and solver-boundary precision."""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from pyepo import EPO, dsl
from pyepo.data.dataset import optDataset
from pyepo.func.utils import _close_pool, _solve_batch
from pyepo.metric import SPOError, regret
from pyepo.metric.regret import calRegret
from pyepo.metric.unambregret import calUnambRegret
from pyepo.model import knapsackModel
from pyepo.model.ort.knapsack import knapsackCpModel
from pyepo.model.ort.shortestpath import shortestPathCpModel
from pyepo.utils import costToNumpy

from .conftest import requires_copt, requires_gurobi, requires_jax, requires_ortools

_HOST_BACKENDS = [
    pytest.param("gurobi", marks=requires_gurobi),
    pytest.param("copt", marks=requires_copt),
    pytest.param("ortools", marks=requires_ortools),
]


def _knapsack(backend):
    return knapsackModel(np.ones((1, 2)), np.array([1]), backend=backend)


def test_cost_conversion_preserves_input_precision_when_requested():
    costs = np.array([100_000_000.0, 100_000_001.0])
    np.testing.assert_array_equal(costToNumpy(costs, dtype=None), costs)
    np.testing.assert_array_equal(costToNumpy(costs.tolist(), dtype=None), costs)
    assert costToNumpy(costs, dtype=None).dtype == np.float64
    assert costToNumpy(costs.astype(np.float32), dtype=None).dtype == np.float32
    # Existing helper default stays unchanged for callers who want float32.
    assert costToNumpy(costs.tolist()).dtype == np.float32


@requires_ortools
def test_cpsat_unique_feasible_solution_has_zero_regret_with_submicro_cost():
    model = shortestPathCpModel((1, 2))
    costs = np.array([[4e-7]])
    model.setObj(costs[0])
    for instance in (model, model.copy()):
        sol, obj = instance.solve()
        np.testing.assert_array_equal(sol, [1])
        assert obj == costs[0, 0]
        assert calRegret(instance, costs[0], costs[0], obj) == 0
        assert SPOError(costs, costs, instance) == 0


@requires_ortools
def test_cpsat_native_min_objective_distinguishes_submicro_paths():
    model = shortestPathCpModel((2, 2))
    # Both routes would round to zero under the old fixed 1e6 scaling.
    true = np.array([1e-7 if edge in ((0, 1), (1, 3)) else 2e-7 for edge in model.arcs])
    pred = np.array([2e-7 if edge in ((0, 1), (1, 3)) else 1e-7 for edge in model.arcs])
    model.setObj(true)
    sol, obj = model.solve()
    assert obj == pytest.approx(2e-7, abs=1e-15)
    assert obj == np.dot(true, sol)
    assert calRegret(model, pred, true, obj) == pytest.approx(2e-7, abs=1e-15)


@requires_ortools
def test_cpsat_native_max_objective_and_batch_units():
    model = knapsackCpModel(np.ones((1, 2)), np.array([1]))
    costs = np.array([[1e8, 1e8 + 1]])
    model.setObj(costs[0])
    sol, obj = model.solve()
    np.testing.assert_array_equal(sol, [0, 1])
    assert obj == 1e8 + 1
    assert model.copy().solve()[1] == obj
    # Adding a constraint copies the original objective, not a rounded version.
    assert model.addConstr([0, 1], 0).solve()[1] == 1e8
    assert SPOError(costs, costs, model) == 0
    # The rounded tie-set coefficients are ~1e13; the former 1e6
    # constraint scale overflowed int64 despite the integral left-hand side.
    assert calUnambRegret(model, costs[0], costs[0], obj) == 0
    sol_batch, obj_batch = _solve_batch(costs, model, 1, None)
    assert sol_batch.dtype == obj_batch.dtype == torch.float64
    np.testing.assert_array_equal(sol_batch.numpy(), [[0, 1]])
    assert obj_batch.item() == obj


@pytest.mark.parametrize("backend", _HOST_BACKENDS)
def test_host_solver_boundaries_preserve_explicit_float64(backend):
    model = _knapsack(backend)
    costs = np.array([1e8, 1e8 + 1])
    # The explicit array, a Python list, and a tensor use the same objective.
    for value in (costs, costs.tolist(), torch.from_numpy(costs)):
        model.setObj(value)
        sol, obj = model.solve()
        np.testing.assert_array_equal(sol, [0, 1])
        assert obj == 1e8 + 1
    assert calRegret(model, costs, costs, obj) == 0
    assert SPOError(costs[None], costs[None], model) == 0


@requires_gurobi
def test_compiled_partial_prediction_preserves_fixed_cost_and_offset():
    x = dsl.Variable(1, vtype=EPO.BINARY)
    y = dsl.Variable(1, vtype=EPO.BINARY)
    c = dsl.Parameter(1)
    model = dsl.Problem(
        dsl.Maximize(c @ x + (np.array([1e8]) @ y + 7)), [x[0] + y[0] <= 1]
    ).compile(backend="gurobi")
    true = np.array([[1e8 + 1]])
    pred = np.array([[1e8 - 1]])
    model.setObj(true[0])
    sol, obj = model.solve()
    np.testing.assert_array_equal(sol, [1, 0])
    assert obj == 1e8 + 8
    assert calRegret(model, pred[0], true[0], obj) == 1
    assert SPOError(true, true, model) == 0
    ds = optDataset(model, true, true, dtype=torch.float64)
    assert ds.objs[0].item() == obj
    assert regret(lambda x: x, model, DataLoader(ds), reduction="sum") == 0
    assert regret(lambda x: pred, model, DataLoader(ds), reduction="sum") == 1


@requires_ortools
def test_dataset_precision_explicit_and_default_dtypes():
    model = _knapsack("ortools")
    costs = np.array([[1e8, 1e8 + 1]])
    ds = optDataset(model, costs, costs)
    assert all(field.dtype == torch.float32 for field in ds[0])
    assert ds.objs[0].item() == 1e8
    assert regret(lambda x: x, model, DataLoader(ds), reduction="sum") == 0
    precise = optDataset(model, costs, costs, dtype=torch.float64)
    assert all(field.dtype == torch.float64 for field in precise[0])
    np.testing.assert_array_equal(precise.sols.numpy(), [[0, 1]])
    assert precise.objs[0].item() == 1e8 + 1
    assert regret(lambda x: x, model, DataLoader(precise), reduction="sum") == 0

    def wrong(x):
        return np.array([[1e8 + 1, 1e8]])

    assert regret(wrong, model, DataLoader(precise), reduction="sum") == 1


@requires_gurobi
def test_dataset_does_not_label_unrepresentable_float32_costs():
    # The float64 optimum is item 1; in float32 the pair of items 2 and 3
    # is strictly better. Label the coefficients actually stored for training.
    model = knapsackModel(np.array([[2, 1, 1]]), np.array([2]), backend="gurobi")
    model._model.Params.MIPGap = 0.0
    costs = np.array([[199999990.0, 99999992.0, 99999996.0]])
    ds = optDataset(model, costs, costs)
    model.setObj(ds.costs[0])
    expected, obj = model.solve()
    np.testing.assert_array_equal(expected, [0, 1, 1])
    np.testing.assert_array_equal(ds.sols[0].numpy(), expected)
    assert ds.objs[0].item() == np.float32(obj)
    precise = optDataset(model, costs, costs, dtype=torch.float64)
    np.testing.assert_array_equal(precise.sols[0].numpy(), [1, 0, 0])


@requires_ortools
@pytest.mark.slow
def test_multiprocess_batch_preserves_objective_precision():
    from pyepo.func.runtime import create_solver_pool

    model = _knapsack("ortools")
    costs = np.array([[1e8, 1e8 + 1], [1e8 + 1, 1e8]])
    pool = create_solver_pool(model, 2)
    try:
        serial = _solve_batch(costs, model, 1, None)
        parallel = _solve_batch(costs, model, 2, pool)
        for expected, actual in zip(serial, parallel):
            assert actual.dtype == torch.float64
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        np.testing.assert_array_equal(parallel[0].numpy(), [[0, 1], [1, 0]])
        np.testing.assert_array_equal(parallel[1].numpy(), [1e8 + 1, 1e8 + 1])
    finally:
        _close_pool(pool)


@requires_ortools
@requires_jax
def test_jax_host_callback_respects_x64_and_float32():
    import jax
    import jax.numpy as jnp

    from pyepo.func.jax.utils import _solve_batch_callback

    model = _knapsack("ortools")
    old_x64 = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_enable_x64", True)
        solve = jax.jit(lambda c: _solve_batch_callback(c, model))
        sols, objs = solve(jnp.asarray([[1e8, 1e8 + 1]], dtype=jnp.float64))
        assert sols.dtype == objs.dtype == jnp.float64
        np.testing.assert_array_equal(sols, [[0, 1]])
        np.testing.assert_array_equal(objs, [1e8 + 1])
        sols, objs = solve(jnp.asarray([[1, 2]], dtype=jnp.float32))
        assert sols.dtype == objs.dtype == jnp.float32
        np.testing.assert_array_equal(sols, [[0, 1]])
        np.testing.assert_array_equal(objs, [2])
    finally:
        jax.config.update("jax_enable_x64", old_x64)
