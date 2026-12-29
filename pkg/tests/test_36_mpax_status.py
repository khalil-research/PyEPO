"""MPAX solve-status contracts across models, labels, losses and metrics."""

import re

import numpy as np
import pytest
import torch

from .conftest import requires_mpax

pytestmark = requires_mpax


@pytest.fixture(scope="module")
def infeasible_model():
    from pyepo import dsl

    x, c = dsl.Variable(1, lb=0, ub=1), dsl.Parameter(1)
    return dsl.Problem(dsl.Minimize(c @ x), [x >= 2]).compile("mpax")


def test_single_solve_rejects_infeasible_problem(infeasible_model):
    infeasible_model.setObj([1.0])
    with pytest.raises(RuntimeError, match="PRIMAL_INFEASIBLE"):
        infeasible_model.solve()


def test_single_solve_rejects_unbounded_problem():
    from pyepo import dsl

    x, c = dsl.Variable(1, lb=0, ub=float("inf")), dsl.Parameter(1)
    model = dsl.Problem(dsl.Minimize(c @ x), [x >= 1]).compile("mpax")
    model.setObj([-1.0])
    with pytest.raises(RuntimeError, match="DUAL_INFEASIBLE"):
        model.solve()


def test_custom_model_rejects_infeasible_problem():
    from pyepo.model.mpax.knapsack import knapsackModel

    # The predefined MPAX knapsack model uses the base solve() rather
    # than the DSL-compiled override. Add an infeasible bound x <= -1.
    model = knapsackModel(np.ones((1, 2)), [1]).addConstr([1, 0], -1)
    model.setObj([1, 1])
    with pytest.raises(RuntimeError, match="PRIMAL_INFEASIBLE"):
        model.solve()


def test_dataset_rejects_infeasible_problem(infeasible_model):
    from pyepo.data.dataset import optDataset

    with pytest.raises(RuntimeError, match="PRIMAL_INFEASIBLE"):
        optDataset(infeasible_model, np.zeros((2, 1)), np.ones((2, 1)), solve_batch_size=2)


def test_torch_batch_rejects_infeasible_problem(infeasible_model):
    from pyepo.func.utils import _solve_batch

    with pytest.raises(RuntimeError, match="PRIMAL_INFEASIBLE"):
        _solve_batch(torch.ones((2, 1)), infeasible_model, 1, None)


def test_regret_rejects_infeasible_problem(infeasible_model):
    from torch.utils.data import DataLoader, TensorDataset

    from pyepo.metric.regret import regret

    # An externally supplied dataset must not allow invalid predicted
    # solutions to slip through the batched regret path.
    dataset = TensorDataset(*(torch.ones((2, 1)) for _ in range(4)))
    with pytest.raises(RuntimeError, match="PRIMAL_INFEASIBLE"):
        regret(
            lambda feats: np.ones_like(feats), infeasible_model, DataLoader(dataset, batch_size=2)
        )


@pytest.mark.parametrize("jitted", [False, True])
def test_jax_batch_rejects_infeasible_problem(infeasible_model, jitted):
    import jax
    import jax.numpy as jnp

    from pyepo.func.jax.utils import _solve_batch_mpax

    def solve(cost):
        return _solve_batch_mpax(cost, infeasible_model)

    if jitted:
        solve = jax.jit(solve)
    # JAX may execute asynchronously on accelerators; synchronize here so
    # an error in the runtime callback surfaces within the assertion.
    with pytest.raises(RuntimeError, match="PRIMAL_INFEASIBLE"):
        jax.block_until_ready(solve(jnp.ones((2, 1))))


def test_jax_jitted_gradient_rejects_infeasible_problem(infeasible_model):
    import jax
    import jax.numpy as jnp

    from pyepo.func.jax import PG

    loss = PG(infeasible_model)
    pred = jnp.ones((1, 1))
    train_step = jax.jit(jax.grad(lambda p: loss(p, jnp.ones_like(p))))
    # Only the gradient is consumed; the check must not disappear when
    # the forward solution/objective is otherwise dead in the compiled graph.
    with pytest.raises(RuntimeError, match="PRIMAL_INFEASIBLE"):
        jax.block_until_ready(train_step(pred))


@pytest.mark.parametrize(
    "status_name",
    [
        "PRIMAL_INFEASIBLE",
        "DUAL_INFEASIBLE",
        "NUMERICAL_ERROR",
        "INVALID_PROBLEM",
        "UNSPECIFIED",
        "OTHER",
        "UNKNOWN(99)",
    ],
)
def test_fatal_status_in_mixed_batch_cannot_be_masked(status_name):
    import jax.numpy as jnp
    from mpax.termination import TerminationStatus

    from pyepo.model.mpax._status import check_result

    fatal = 99 if status_name.startswith("UNKNOWN") else int(TerminationStatus[status_name])
    statuses = jnp.array([int(TerminationStatus.ITERATION_LIMIT), fatal])
    # A limitation in an earlier row must never mask a failure later.
    with pytest.raises(RuntimeError, match=f"status={re.escape(status_name)}.*index=1"):
        check_result(jnp.ones((2, 1)), jnp.ones(2), statuses)


@pytest.mark.parametrize("bad_solution", [False, True])
def test_nonfinite_even_with_optimal_status_is_rejected(bad_solution):
    import jax.numpy as jnp
    from mpax.termination import TerminationStatus

    from pyepo.model.mpax._status import check_result

    sol = jnp.array([[1.0], [jnp.nan if bad_solution else 1.0]])
    obj = jnp.array([1.0, 1.0 if bad_solution else jnp.inf])
    status = jnp.full(2, int(TerminationStatus.OPTIMAL))
    with pytest.raises(RuntimeError, match=r"non-finite.*index=1"):
        check_result(sol, obj, status)


@pytest.mark.parametrize("status_name", ["ITERATION_LIMIT", "TIME_LIMIT"])
def test_finite_limit_results_warn_but_remain_available(status_name, monkeypatch, caplog):
    import jax.numpy as jnp
    from mpax.termination import TerminationStatus

    from pyepo.model.mpax import _status

    monkeypatch.setattr(_status, "_warned_limit_statuses", set())
    sol, obj = jnp.ones((2, 1)), jnp.ones(2)
    limit_status = jnp.full(2, int(TerminationStatus[status_name]))
    for _ in range(2):
        checked_sol, checked_obj = _status.check_result(sol, obj, limit_status)
        np.testing.assert_array_equal(checked_sol, sol)
        np.testing.assert_array_equal(checked_obj, obj)
    warnings = [record.message for record in caplog.records if status_name in record.message]
    assert len(warnings) == 1
    assert "approximate" in warnings[0]
    # Warnings already emitted must not disable later hard-failure checks.
    with pytest.raises(RuntimeError, match="PRIMAL_INFEASIBLE"):
        _status.check_result(sol, obj, jnp.full(2, int(TerminationStatus.PRIMAL_INFEASIBLE)))


def test_jitted_limit_result_warns_but_returns_iterate(monkeypatch, caplog):
    import jax
    import jax.numpy as jnp
    from mpax.termination import TerminationStatus

    from pyepo.model.mpax import _status

    monkeypatch.setattr(_status, "_warned_limit_statuses", set())
    solve = jax.jit(_status.check_result)
    sol, obj = jnp.ones((2, 1)), jnp.ones(2)
    status = jnp.full(2, int(TerminationStatus.ITERATION_LIMIT))
    checked_sol, checked_obj = jax.block_until_ready(solve(sol, obj, status))
    np.testing.assert_array_equal(checked_sol, sol)
    np.testing.assert_array_equal(checked_obj, obj)
    assert "ITERATION_LIMIT" in caplog.text
    assert "approximate" in caplog.text


def test_jitted_valid_result_has_no_host_callback(monkeypatch):
    import jax
    import jax.numpy as jnp
    from mpax.termination import TerminationStatus

    from pyepo.model.mpax import _status

    def unexpected_callback(_summary):
        raise AssertionError("optimal finite results must have no host callback")

    monkeypatch.setattr(_status, "_report_result", unexpected_callback)

    @jax.jit
    def check(x):
        sol, obj = _status.check_result(
            x, x.sum(axis=-1), jnp.full(x.shape[0], int(TerminationStatus.OPTIMAL))
        )
        return sol.sum() + obj.sum()

    assert float(check(jnp.ones((3, 5)))) == pytest.approx(30.0)
    np.testing.assert_array_equal(jax.grad(check)(jnp.ones((3, 5))), np.full((3, 5), 2.0))


def test_jit_vmap_reports_invalid_mapped_batch():
    import jax
    import jax.numpy as jnp
    from mpax.termination import TerminationStatus

    from pyepo.model.mpax._status import check_result

    def check(x, status):
        sol, obj = check_result(x, x.sum(), status)
        return sol.sum() + obj

    mapped = jax.jit(jax.vmap(jax.grad(check)))
    vals = jnp.ones((2, 3))
    np.testing.assert_array_equal(
        mapped(vals, jnp.full(2, int(TerminationStatus.OPTIMAL))), np.full((2, 3), 2.0)
    )
    with pytest.raises(RuntimeError, match="PRIMAL_INFEASIBLE"):
        jax.block_until_ready(
            mapped(
                vals,
                jnp.array(
                    [int(TerminationStatus.OPTIMAL), int(TerminationStatus.PRIMAL_INFEASIBLE)]
                ),
            )
        )
