#!/usr/bin/env python
"""Tests for pyepo.dsl: the symbolic IR core and the solver backends.

The IR tests are solver-free (pure numpy/scipy): the finalized sparse matrices
match hand-derived forms for the canonical shapes (knapsack, shortest path,
portfolio, assignment), the operators are correct, and scope validation fires.
The backend tests are parametrized over Gurobi / COPT (each skipped when its
solver is absent) and check golden equivalence to the legacy hand-written
classes plus solve properties.
"""

import logging

import numpy as np
import pytest

from pyepo import EPO, dsl
from pyepo.model.opt import optModel

from .conftest import (
    requires_copt,
    requires_gurobi,
    requires_mpax,
    requires_ortools,
    solver_atol,
    to_np,
)

# ============================================================
# Variable / Parameter construction
# ============================================================


def test_variable_binary_bounds():
    x = dsl.Variable(4, vtype=EPO.BINARY)
    assert x.size == 4 and (x.vtype == EPO.BINARY).all()
    np.testing.assert_allclose(x.lb, 0)
    np.testing.assert_allclose(x.ub, 1)


def test_variable_default_is_continuous():
    x = dsl.Variable(3)
    assert (x.vtype == EPO.CONTINUOUS).all()


def test_variable_invalid_vtype_rejected():
    with pytest.raises(ValueError):
        dsl.Variable(3, vtype="B")  # must be EPO.VarType, not a raw code


def test_variable_multidim_and_bounds_broadcast():
    x = dsl.Variable((2, 3), lb=-1.0, ub=2.0)
    assert x.shape == (2, 3) and x.size == 6
    np.testing.assert_allclose(x.lb, -1.0)
    np.testing.assert_allclose(x.ub, 2.0)


def test_variable_mixed_vtype_per_entry():
    x = dsl.Variable(4, vtype=[EPO.BINARY, EPO.BINARY, EPO.INTEGER, EPO.CONTINUOUS], lb=0, ub=7)
    assert list(x.vtype) == [EPO.BINARY, EPO.BINARY, EPO.INTEGER, EPO.CONTINUOUS]
    np.testing.assert_allclose(x.ub, [1, 1, 7, 7])  # binary entries forced to [0, 1]


# ============================================================
# Affine algebra vs hand-derived sparse coefficients
# ============================================================


def test_matmul_and_const_constraint():
    W = np.array([[3.0, 4, 3, 6, 4], [4, 5, 2, 3, 5]])
    cap = np.array([12.0, 10.0])
    x = dsl.Variable(5)
    con = W @ x <= cap
    Q, A, sense, b = con.finalize({x: slice(0, 5)}, 5)
    assert Q is None and sense == "<="
    np.testing.assert_allclose(A.toarray(), W)
    np.testing.assert_allclose(b, cap)


def test_affine_offset_absorbed_into_rhs():
    x = dsl.Variable(3)
    con = x.sum() + 2.0 == 5.0  # const folds into rhs (5 - 2)
    _, A, sense, b = con.finalize({x: slice(0, 3)}, 3)
    assert sense == "=="
    np.testing.assert_allclose(A.toarray(), np.ones((1, 3)))
    np.testing.assert_allclose(b, 3.0)


def test_indexing_selects_rows():
    x = dsl.Variable(5)
    _, A, _, _ = (x[[0, 2, 4]] <= 1).finalize({x: slice(0, 5)}, 5)
    expected = np.zeros((3, 5))
    expected[0, 0] = expected[1, 2] = expected[2, 4] = 1.0
    np.testing.assert_allclose(A.toarray(), expected)


def test_scalar_scale_and_subtract():
    x = dsl.Variable(3)
    _, A, _, b = (2.0 * x - 1.0 <= 4.0).finalize({x: slice(0, 3)}, 3)
    np.testing.assert_allclose(A.toarray(), 2.0 * np.eye(3))
    np.testing.assert_allclose(b, 5.0)  # rhs 4 - const(-1) = 5


def test_const_add_broadcasts_to_shape():
    x = dsl.Variable((2, 3))
    a = x + np.ones(3)  # row-broadcast like numpy
    np.testing.assert_allclose(a.const, np.ones(6))
    with pytest.raises(ValueError):
        _ = x + np.arange(6).reshape(3, 2)  # numpy rejects (2,3)+(3,2)


def test_expression_add_requires_matching_shapes():
    x = dsl.Variable(3)
    y = dsl.Variable(2)
    with pytest.raises(TypeError, match="shape"):
        _ = x + y.sum()  # a scalar expression is not silently replicated
    with pytest.raises(TypeError, match="shape"):
        _ = dsl.Variable((2, 3)) + dsl.Variable(3)
    # the explicit lift: a ones-matrix @ expression
    e = x + np.ones((3, 2)) @ y
    _, A, _, _ = (e <= 1.0).finalize({x: slice(0, 3), y: slice(3, 5)}, 5)
    np.testing.assert_allclose(A.toarray(), np.hstack([np.eye(3), np.ones((3, 2))]))


def test_scale_conforms_const_to_expression_shape():
    z = dsl.Variable((2, 3))
    e = z * np.array([1.0, 2.0, 3.0])  # row-broadcast like numpy
    _, A, _, _ = (e <= 1.0).finalize({z: slice(0, 6)}, 6)
    np.testing.assert_allclose(A.toarray(), np.diag(np.tile([1.0, 2.0, 3.0], 2)))
    e = z / np.array([[2.0], [4.0]])  # column-broadcast divide
    _, A, _, _ = (e <= 1.0).finalize({z: slice(0, 6)}, 6)
    np.testing.assert_allclose(A.toarray(), np.diag(np.repeat([0.5, 0.25], 3)))
    with pytest.raises(ValueError):
        _ = dsl.Variable(3) * np.ones((2, 3))  # the constant cannot expand the expression
    with pytest.raises(ValueError):
        _ = dsl.Variable(3) + np.ones((2, 3))


def test_flat_vector_against_multidim_shape_rejected():
    # flat data reshapes to the logical shape; the flat convention lives at setObj/solve
    z = dsl.Variable((2, 3))
    v = np.arange(1.0, 7.0)
    with pytest.raises(ValueError):
        _ = z + v
    with pytest.raises(ValueError):
        _ = z * v
    with pytest.raises(ValueError):
        (z <= v).finalize({z: slice(0, 6)}, 6)
    with pytest.raises(ValueError):
        _ = dsl.Parameter((2, 3)) + v
    e = z + v.reshape(2, 3)
    np.testing.assert_allclose(e.const, v)


def test_sum_negative_axis():
    x = dsl.Variable((2, 3))
    _, A1, _, _ = (x.sum(axis=-1) <= 1).finalize({x: slice(0, 6)}, 6)
    _, A2, _, _ = (x.sum(axis=1) <= 1).finalize({x: slice(0, 6)}, 6)
    np.testing.assert_allclose(A1.toarray(), A2.toarray())
    with pytest.raises(ValueError):
        x.sum(axis=2)  # out of bounds


def test_matrix_rhs_broadcasts_to_lhs_shape():
    x = dsl.Variable((2, 3))
    _, _, _, b1 = (x <= np.ones((2, 3))).finalize({x: slice(0, 6)}, 6)
    _, _, _, b2 = (x <= np.array([1.0, 2.0, 3.0])).finalize({x: slice(0, 6)}, 6)
    np.testing.assert_allclose(b1, np.ones(6))
    np.testing.assert_allclose(b2, np.tile([1.0, 2.0, 3.0], 2))  # row-broadcast over 2 rows


def test_divide_and_quadratic_subtract():
    x = dsl.Variable(2)
    _, A, _, _ = (x / 2.0 <= 1).finalize({x: slice(0, 2)}, 2)
    np.testing.assert_allclose(A.toarray(), 0.5 * np.eye(2))
    con = x @ x - 1.0 <= 0.0  # Quadratic - const
    Q, _, sense, b = con.finalize({x: slice(0, 2)}, 2)
    np.testing.assert_allclose(Q.toarray(), np.eye(2))
    assert sense == "<="
    np.testing.assert_allclose(b, 1.0)  # rhs 0 - const(-1) = 1


# ============================================================
# Full problems: finalized IR vs hand-derived
# ============================================================


def test_knapsack_ir():
    W = np.array([[3.0, 4, 3, 6, 4], [4, 5, 2, 3, 5], [5, 4, 6, 2, 3]])
    cap = np.array([12.0, 10, 15])
    x = dsl.Variable(5, vtype=EPO.BINARY)
    c = dsl.Parameter(5)
    prob = dsl.Problem(dsl.Maximize(c @ x), [W @ x <= cap])
    assert prob.num_vars == 5 and prob.num_cost == 5
    assert prob.objective.modelSense == EPO.MAXIMIZE
    Q, A, sense, b = prob.constrs[0]
    assert Q is None and sense == "<="
    np.testing.assert_allclose(A.toarray(), W)
    np.testing.assert_allclose(b, cap)
    assert (prob.var_type == EPO.BINARY).all()


def test_shortestpath_equality_ir():
    # generic flow-conservation equality A_eq x = b
    A_eq = np.array([[1.0, 1, 0, 0], [-1, 0, 1, 0], [0, -1, -1, 1]])
    b_eq = np.array([1.0, 0, -1])
    x = dsl.Variable(4)
    c = dsl.Parameter(4)
    prob = dsl.Problem(dsl.Minimize(c @ x), [A_eq @ x == b_eq])
    _, A, sense, b = prob.constrs[0]
    assert sense == "=="
    np.testing.assert_allclose(A.toarray(), A_eq)
    np.testing.assert_allclose(b, b_eq)
    assert prob.objective.modelSense == EPO.MINIMIZE


def test_assignment_ir():
    x = dsl.Variable((3, 3), vtype=EPO.BINARY)
    c = dsl.Parameter((3, 3))
    prob = dsl.Problem(dsl.Minimize(dsl.sum(c * x)), [x.sum(axis=1) == 1, x.sum(axis=0) == 1])
    assert prob.num_cost == 9
    _, Ar, _, _ = prob.constrs[0]
    _, Ac, _, _ = prob.constrs[1]
    np.testing.assert_allclose(Ar.toarray(), np.kron(np.eye(3), np.ones((1, 3))))
    np.testing.assert_allclose(Ac.toarray(), np.kron(np.ones((1, 3)), np.eye(3)))


def test_portfolio_quadratic_constraint_ir():
    rng = np.random.default_rng(0)
    cov = np.cov(rng.standard_normal((50, 5)), rowvar=False)
    budget = 2.25 * cov.mean()
    x = dsl.Variable(5, lb=0)
    c = dsl.Parameter(5)
    prob = dsl.Problem(dsl.Maximize(c @ x), [x.sum() == 1, x @ cov @ x <= budget])
    _, As, _, bs = prob.constrs[0]
    Qq, Aq, sq, bq = prob.constrs[1]
    np.testing.assert_allclose(As.toarray(), np.ones((1, 5)))
    np.testing.assert_allclose(bs, 1.0)
    assert sq == "<=" and Qq is not None
    np.testing.assert_allclose(Qq.toarray(), (cov + cov.T) / 2)  # symmetric quadratic part
    np.testing.assert_allclose(Aq.toarray(), 0.0)  # no linear part
    np.testing.assert_allclose(bq, budget)
    np.testing.assert_allclose(prob.var_lb, 0.0)


def test_quadratic_equality_constraint():
    x = dsl.Variable(2)
    c = dsl.Parameter(2)
    cov = np.array([[1.0, 0.0], [0.0, 1.0]])
    prob = dsl.Problem(dsl.Minimize(c @ x), [x @ cov @ x == 1.0])
    Q, _, sense, b = prob.constrs[0]  # `==` builds a real Constraint
    assert sense == "==" and Q is not None
    np.testing.assert_allclose(Q.toarray(), cov)
    np.testing.assert_allclose(b, 1.0)


def test_xQx_finalizes_symmetric():
    rng = np.random.default_rng(1)
    M = rng.standard_normal((4, 4))
    x = dsl.Variable(4)
    q = (x @ M @ x).finalize_Q({x: slice(0, 4)}, 4)
    np.testing.assert_allclose(q.toarray(), (M + M.T) / 2)  # x @ M @ x symmetrizes M


def test_quadratic_scale_and_add():
    x = dsl.Variable(2)
    A = np.eye(2)
    B = np.array([[0.0, 1.0], [1.0, 0.0]])
    Q = (0.5 * (x @ A @ x) + x @ B @ x).finalize_Q({x: slice(0, 2)}, 2)
    np.testing.assert_allclose(Q.toarray(), 0.5 * A + B)  # scalar scale + merge


def test_qp_objective_offset():
    rng = np.random.default_rng(2)
    Sig = rng.standard_normal((3, 3))
    Sig = Sig @ Sig.T  # PSD
    x = dsl.Variable(3)
    c = dsl.Parameter(3)
    prob = dsl.Problem(dsl.Minimize(c @ x + x @ Sig @ x), [x.sum() == 1])
    assert prob.obj_Q is not None
    np.testing.assert_allclose(prob.obj_Q.toarray(), Sig)  # already symmetric


def test_objective_only_variable_assigned():
    x = dsl.Variable(3)
    y = dsl.Variable(2, lb=0, ub=2)
    c = dsl.Parameter(3)
    prob = dsl.Problem(dsl.Minimize(c @ x + 2 * y.sum()), [x.sum() >= 1])
    assert prob.num_vars == 5  # y gets a flat slice
    np.testing.assert_allclose(prob.fixed_cost, [0, 0, 0, 2, 2])


def test_objective_constant_becomes_offset():
    x = dsl.Variable(2, lb=0, ub=1)
    c = dsl.Parameter(2)
    prob = dsl.Problem(dsl.Minimize(c @ x + (x - 1) @ (x - 1)), [x.sum() >= 0.0])
    assert prob.obj_offset == pytest.approx(2.0)  # (x-1)@(x-1) carries +2


def test_problem_finalization_snapshots_sense_and_variable_name():
    x = dsl.Variable(2, vtype=EPO.BINARY, name="original")
    c = dsl.Parameter(2)
    objective = dsl.Minimize(c @ x)
    prob = dsl.Problem(objective, [x.sum() <= 1])

    objective.modelSense = EPO.MAXIMIZE
    x.name = "mutated"

    assert prob.modelSense == EPO.MINIMIZE
    assert prob.cost_var_name == "original"
    assert "min" in repr(prob)


# ============================================================
# relax
# ============================================================


def test_relax_clears_vtypes_keeps_bounds():
    x = dsl.Variable(4, vtype=EPO.BINARY)
    c = dsl.Parameter(4)
    prob = dsl.Problem(dsl.Maximize(c @ x), [x.sum() <= 2])
    rel = prob.relax()
    assert (rel.var_type == EPO.CONTINUOUS).all()
    np.testing.assert_allclose(rel.var_lb, 0.0)
    np.testing.assert_allclose(rel.var_ub, 1.0)
    assert (prob.var_type == EPO.BINARY).all()  # original unchanged


def test_relax_is_independent_of_original_problem():
    x = dsl.Variable(3, vtype=EPO.BINARY)
    c = dsl.Parameter(3)
    prob = dsl.Problem(dsl.Minimize(c @ x + np.ones(3) @ x), [x.sum() <= 2])
    rel = prob.relax()

    rel.fixed_cost[0] = 99
    rel.var_lb[0] = 99
    rel.constrs[0][1].data[0] = 99

    np.testing.assert_array_equal(prob.fixed_cost, np.ones(3))
    np.testing.assert_array_equal(prob.var_lb, np.zeros(3))
    assert not np.any(prob.constrs[0][1].data == 99)


# ============================================================
# Validation
# ============================================================


def test_objective_must_be_parametric():
    x = dsl.Variable(3)
    with pytest.raises(TypeError):
        dsl.Minimize(x.sum())  # no Parameter


def test_parameter_cannot_form_constraint():
    x = dsl.Variable(3)
    c = dsl.Parameter(3)
    with pytest.raises(TypeError):
        _ = c @ x <= 1.0  # ParametricObjective has no <=


def test_two_parameters_rejected():
    x = dsl.Variable(3)
    y = dsl.Variable(3)
    c1 = dsl.Parameter(3)
    c2 = dsl.Parameter(3)
    with pytest.raises(TypeError):
        _ = c1 @ x + c2 @ y  # two ParametricObjective


def test_parameter_size_mismatch_rejected():
    x = dsl.Variable(4)
    c = dsl.Parameter(3)
    with pytest.raises(TypeError):
        _ = c @ x  # 3 != 4


def test_parameter_forbidden_ops():
    c = dsl.Parameter(3)
    for bad in (lambda: c == 5, lambda: c <= 5, lambda: -c, lambda: c[0], lambda: 5 - c):
        with pytest.raises(TypeError):
            bad()


def test_constraint_rhs_must_be_constant():
    x = dsl.Variable(3)
    c = dsl.Parameter(3)
    with pytest.raises(TypeError):
        _ = x.sum() <= c  # Parameter as rhs
    with pytest.raises(TypeError):
        _ = x - c  # Affine - Parameter


def test_objective_rejects_constant():
    x = dsl.Variable(3)
    c = dsl.Parameter(3)
    with pytest.raises(TypeError):
        _ = c @ x + 5.0  # a constant term has no effect


def test_objective_rejects_vector_term():
    x = dsl.Variable(3)
    y = dsl.Variable(2)
    c = dsl.Parameter(3)
    with pytest.raises(TypeError):
        _ = c @ x + y  # un-reduced vector term


def test_constraint_list_elements_validated():
    x = dsl.Variable(3)
    c = dsl.Parameter(3)
    with pytest.raises(TypeError):
        dsl.Problem(dsl.Minimize(c @ x), [x.sum()])  # Affine, not a Constraint


# ============================================================
# Partial prediction: known + predicted costs
# ============================================================


def test_partial_prediction_ir():
    x = dsl.Variable(3)
    y = dsl.Variable(2)
    c = dsl.Parameter(3)
    d = np.array([1.0, 2.0])
    prob = dsl.Problem(dsl.Minimize(c @ x + d @ y), [x.sum() + y.sum() == 1])
    assert prob.num_cost == 3 and prob.num_vars == 5
    assert list(prob.c_pred_index) == [0, 1, 2]  # x predicted
    np.testing.assert_allclose(prob.fixed_cost, [0, 0, 0, 1, 2])  # d fixed on y


def test_slice_prediction_ir():
    x = dsl.Variable(5)
    c = dsl.Parameter(2)
    d = np.array([3.0, 4.0, 5.0])
    prob = dsl.Problem(dsl.Minimize(c @ x[:2] + d @ x[2:]), [x.sum() == 1])
    assert list(prob.c_pred_index) == [0, 1]  # first 2 of x predicted
    np.testing.assert_allclose(prob.fixed_cost, [0, 0, 3, 4, 5])  # rest of x fixed


def test_base_offset_equals_two_terms():
    x = dsl.Variable(3)
    c = dsl.Parameter(3)
    d = np.array([1.0, 2.0, 3.0])
    combined = dsl.Problem(dsl.Minimize((d + c) @ x), [x.sum() == 1])  # (d + c) @ x
    two_term = dsl.Problem(dsl.Minimize(c @ x + d @ x), [x.sum() == 1])  # c @ x + d @ x
    np.testing.assert_allclose(combined.fixed_cost, d)
    np.testing.assert_allclose(two_term.fixed_cost, d)
    assert list(combined.c_pred_index) == list(two_term.c_pred_index) == [0, 1, 2]


# ============================================================
# Backend tests: native (Gurobi / COPT) and generic open-solver (Pyomo / OR-Tools)
# ============================================================

_PYOMO_SOLVER = "appsi_highs"
_ORTOOLS_SOLVER = "scip"

try:
    from pyomo.environ import SolverFactory as _SolverFactory

    # appsi raises ApplicationError (not False) when HiGHS is absent
    _HAS_HIGHS = bool(_SolverFactory(_PYOMO_SOLVER).available())
except Exception:  # noqa: BLE001
    _HAS_HIGHS = False

requires_pyomo_highs = pytest.mark.skipif(not _HAS_HIGHS, reason="Pyomo + HiGHS not available")

_BACKENDS = [  # native: MVar, QP, introspection
    pytest.param("gurobi", marks=requires_gurobi),
    pytest.param("copt", marks=requires_copt),
]
_GENERIC = [  # generic: open solvers only
    pytest.param("pyomo", marks=requires_pyomo_highs),
    pytest.param("ortools", marks=requires_ortools),
]
_ALL = _BACKENDS + _GENERIC  # solver-agnostic property tests


def _legacy(backend):
    # the legacy hand-written model module for this backend
    if backend == "gurobi":
        import pyepo.model.grb as m
    else:
        import pyepo.model.copt as m
    return m


def _kw(backend):
    # generic backends need an open solver; native backends take none
    return {"pyomo": {"solver": _PYOMO_SOLVER}, "ortools": {"solver": _ORTOOLS_SOLVER}}.get(
        backend, {}
    )


@pytest.mark.parametrize("backend", _ALL)
def test_compiled_model_rebuild_preserves_problem_and_backend_config(backend):
    x = dsl.Variable(3, vtype=EPO.BINARY)
    c = dsl.Parameter(3)
    comp = dsl.Problem(dsl.Maximize(c @ x), [x.sum() <= 2]).compile(backend=backend, **_kw(backend))
    rebuilt = comp.rebuild()

    assert type(rebuilt) is type(comp)
    assert rebuilt.problem is not comp.problem
    assert rebuilt.problem.num_vars == comp.problem.num_vars
    assert rebuilt.params == comp.params
    if hasattr(comp, "solver"):
        assert rebuilt.solver == comp.solver


@pytest.mark.parametrize("backend", _ALL)
def test_compilers_use_finalized_problem_sense(backend):
    x = dsl.Variable(2, vtype=EPO.BINARY)
    c = dsl.Parameter(2)
    objective = dsl.Minimize(c @ x)
    problem = dsl.Problem(objective, [x.sum() <= 1])
    objective.modelSense = EPO.MAXIMIZE

    compiled = problem.compile(backend=backend, **_kw(backend))

    assert compiled.modelSense == EPO.MINIMIZE


@pytest.mark.parametrize("backend", _ALL)
def test_compiled_constructor_and_config_are_independent(backend):
    x = dsl.Variable(3, vtype=EPO.BINARY)
    c = dsl.Parameter(3)
    problem = dsl.Problem(dsl.Maximize(c @ x), [x.sum() <= 2])
    comp = problem.compile(backend=backend, **_kw(backend))

    problem.fixed_cost[0] = 99
    config = comp.get_config()
    config["problem"].fixed_cost[1] = 99
    config["params"]["sentinel"] = 99

    np.testing.assert_array_equal(comp.problem.fixed_cost, np.zeros(3))
    assert "sentinel" not in comp.params


@pytest.mark.parametrize("backend", _ALL)
def test_compiled_copy_preserves_objective(backend):
    x = dsl.Variable(3, vtype=EPO.BINARY)
    c = dsl.Parameter(3)
    comp = dsl.Problem(dsl.Maximize(c @ x), [x.sum() <= 1]).compile(backend=backend, **_kw(backend))
    comp.setObj([1.0, 2.0, 3.0])

    _, obj = comp.solve()
    copied = comp.copy()
    _, copied_obj = copied.solve()

    assert copied_obj == pytest.approx(obj)
    copied.setObj([-3.0, -2.0, -1.0])
    assert comp.solve()[1] == pytest.approx(obj)


@pytest.mark.parametrize("backend", _ALL)
def test_compiled_infeasible_solve_raises_clearly(backend):
    x = dsl.Variable(1, vtype=EPO.BINARY)
    c = dsl.Parameter(1)
    comp = dsl.Problem(dsl.Minimize(c @ x), [x >= 1, x <= 0]).compile(
        backend=backend, **_kw(backend)
    )
    comp.setObj([1.0])

    with pytest.raises(RuntimeError, match="found no solution"):
        comp.solve()


@pytest.mark.parametrize("backend", _BACKENDS)
def test_knapsack_matches_legacy(backend):
    W = np.array([[3.0, 4, 3, 6, 4], [4, 5, 2, 3, 5], [5, 4, 6, 2, 3]])
    cap = np.array([12.0, 10, 15])
    legacy = _legacy(backend).knapsackModel(W, cap)
    x = dsl.Variable(5, vtype=EPO.BINARY)
    c = dsl.Parameter(5)
    comp = dsl.Problem(dsl.Maximize(c @ x), [W @ x <= cap]).compile(backend=backend, **_kw(backend))
    assert isinstance(comp, optModel) and comp.num_cost == 5
    rng = np.random.default_rng(0)
    for _ in range(30):
        cost = rng.standard_normal(5)
        legacy.setObj(cost)
        _, obj_l = legacy.solve()
        comp.setObj(cost)
        _, obj_d = comp.solve()
        assert obj_d == pytest.approx(obj_l, abs=1e-6)  # golden objective


@pytest.mark.parametrize("backend", _BACKENDS)
def test_relax_matches_legacy_lp(backend):
    W = np.array([[3.0, 4, 3, 6, 4], [4, 5, 2, 3, 5]])
    cap = np.array([9.0, 8.0])
    legacy_lp = _legacy(backend).knapsackModel(W, cap).relax()
    x = dsl.Variable(5, vtype=EPO.BINARY)
    c = dsl.Parameter(5)
    comp_lp = (
        dsl.Problem(dsl.Maximize(c @ x), [W @ x <= cap])
        .compile(backend=backend, **_kw(backend))
        .relax()
    )
    assert (comp_lp.problem.var_type == EPO.CONTINUOUS).all()
    rng = np.random.default_rng(1)
    for _ in range(20):
        cost = rng.standard_normal(5)
        legacy_lp.setObj(cost)
        _, obj_l = legacy_lp.solve()
        comp_lp.setObj(cost)
        _, obj_d = comp_lp.solve()
        assert obj_d == pytest.approx(obj_l, abs=1e-6)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_portfolio_quadratic_constraint_solves(backend):
    rng = np.random.default_rng(2)
    cov = np.cov(rng.standard_normal((60, 5)), rowvar=False)
    budget = 2.25 * cov.mean()
    x = dsl.Variable(5, lb=0)
    c = dsl.Parameter(5)
    comp = dsl.Problem(dsl.Maximize(c @ x), [x.sum() == 1, x @ cov @ x <= budget]).compile(
        backend=backend, **_kw(backend)
    )
    comp.setObj(rng.standard_normal(5))
    sol, _ = comp.solve()
    assert sol.sum() == pytest.approx(1.0, abs=1e-5)  # budget constraint
    assert sol @ ((cov + cov.T) / 2) @ sol <= budget + 1e-6  # risk constraint
    assert (sol >= -1e-6).all()  # lb = 0


@pytest.mark.parametrize("backend", _ALL)
def test_assignment_solves_to_permutation(backend):
    n = 4
    x = dsl.Variable((n, n), vtype=EPO.BINARY)
    c = dsl.Parameter((n, n))
    comp = dsl.Problem(
        dsl.Minimize(dsl.sum(c * x)), [x.sum(axis=1) == 1, x.sum(axis=0) == 1]
    ).compile(backend=backend, **_kw(backend))
    rng = np.random.default_rng(3)
    comp.setObj(rng.standard_normal(n * n))
    sol, _ = comp.solve()
    P = np.asarray(sol).reshape(n, n)
    np.testing.assert_allclose(P.sum(axis=0), 1)  # permutation
    np.testing.assert_allclose(P.sum(axis=1), 1)


@pytest.mark.parametrize("backend", [*_BACKENDS, pytest.param("mpax", marks=requires_mpax)])
def test_qp_objective_solves(backend):
    # objective c @ x + xT Sig x (convention: xᵀQx, not ½xᵀQx)
    Sig = np.array([[2.0, 0.5], [0.5, 1.0]])
    x = dsl.Variable(2, lb=0)
    c = dsl.Parameter(2)
    comp = dsl.Problem(dsl.Minimize(c @ x + x @ Sig @ x), [x.sum() == 1]).compile(
        backend=backend, **_kw(backend)
    )
    atol = solver_atol(comp, exact=1e-3, first_order=1e-2)
    comp.setObj(np.zeros(2))  # zero linear cost: pure quadratic
    _, obj = comp.solve()
    grid = np.linspace(0, 1, 2001)
    brute = min(np.array([t, 1 - t]) @ Sig @ np.array([t, 1 - t]) for t in grid)
    assert obj == pytest.approx(brute, abs=atol)
    comp.setObj([1.0, 1.0])  # + linear term: c @ x = 1 on the simplex
    _, obj2 = comp.solve()
    assert obj2 == pytest.approx(obj + 1.0, abs=atol)


@pytest.mark.parametrize("backend", _ALL)
def test_mixed_vtype_solves(backend):
    # mixed-type cost variable
    x = dsl.Variable(3, vtype=[EPO.BINARY, EPO.INTEGER, EPO.CONTINUOUS], lb=0, ub=10)
    c = dsl.Parameter(3)
    comp = dsl.Problem(dsl.Maximize(c @ x), [x.sum() <= 4.5]).compile(
        backend=backend, **_kw(backend)
    )
    comp.setObj([1.0, 1.0, 1.0])
    sol, _ = comp.solve()
    assert sol[0] in (0.0, 1.0)  # binary entry
    assert abs(sol[1] - round(sol[1])) < 1e-6  # integer entry
    assert sol.sum() <= 4.5 + 1e-6


@pytest.mark.parametrize("backend", _ALL)
def test_addconstr_cost_space(backend):
    W = np.array([[3.0, 4, 3, 6, 4]])
    cap = np.array([9.0])
    x = dsl.Variable(5, vtype=EPO.BINARY)
    c = dsl.Parameter(5)
    comp = dsl.Problem(dsl.Maximize(c @ x), [W @ x <= cap]).compile(backend=backend, **_kw(backend))
    comp2 = comp.addConstr([1, 1, 1, 0, 0], 1.0)  # cost-space cut (copy + add)
    comp2.setObj(np.ones(5))
    sol, _ = comp2.solve()
    assert np.asarray(sol)[:3].sum() <= 1 + 1e-6


@pytest.mark.parametrize("backend", _ALL)
def test_addconstr_snapshots_coefficients(backend):
    x = dsl.Variable(3, vtype=EPO.BINARY)
    c = dsl.Parameter(3)
    comp = dsl.Problem(dsl.Maximize(c @ x), [x.sum() <= 2]).compile(backend=backend, **_kw(backend))
    coefs = np.array([1.0, 0.0, 0.0])
    constrained = comp.addConstr(coefs, 1.0)
    coefs.fill(9)

    np.testing.assert_array_equal(constrained._extra_constrs[-1][0], [1.0, 0.0, 0.0])


@pytest.mark.parametrize("backend", [*_BACKENDS, pytest.param("mpax", marks=requires_mpax)])
def test_setobj_scatters_when_dims_coincide(backend):
    # full coverage with a known base: setObj input is the predicted cost, not the full one
    x = dsl.Variable(2, lb=0, ub=1)
    c = dsl.Parameter(2)
    comp = dsl.Problem(dsl.Minimize((c + 1.0) @ x), [x.sum() >= 0.0]).compile(
        backend=backend, **_kw(backend)
    )
    comp.setObj(np.array([1.0, -3.0]))  # full coefficients [2, -2]
    sol, obj = comp.solve()
    atol = solver_atol(comp, exact=1e-6, first_order=1e-2)
    np.testing.assert_allclose(to_np(sol), [0.0, 1.0], atol=atol)
    assert obj == pytest.approx(-2.0, abs=atol)


@requires_gurobi
def test_setobj_applies_permutation():
    # a permuted full-coverage prediction lands on the permuted positions
    x = dsl.Variable(3, lb=0, ub=1)
    c = dsl.Parameter(3)
    comp = dsl.Problem(dsl.Minimize(c @ x[[2, 1, 0]]), [x.sum() >= 0.0]).compile("gurobi")
    comp.setObj(np.array([1.0, 2.0, -1.0]))  # lands as [-1, 2, 1]
    sol, obj = comp.solve()
    np.testing.assert_allclose(to_np(sol), [1.0, 0.0, 0.0], atol=1e-6)
    assert obj == pytest.approx(-1.0, abs=1e-6)


@requires_gurobi
def test_setobj_rejects_wrong_length():
    x = dsl.Variable(3, lb=0, ub=1)
    c = dsl.Parameter(3)
    comp = dsl.Problem(dsl.Minimize(c @ x), [x.sum() >= 1]).compile("gurobi")
    with pytest.raises(ValueError):
        comp.setObj(np.array([5.0]))  # no silent broadcast


@requires_gurobi
def test_setfullobj_matches_scatter():
    # the internal full-space protocol agrees with the user-facing scatter
    x = dsl.Variable(2, lb=0, ub=1)
    y = dsl.Variable(1, lb=0, ub=1)
    c = dsl.Parameter(2)
    comp = dsl.Problem(dsl.Minimize(c @ x + np.array([5.0]) @ y), [x.sum() + y.sum() >= 1]).compile(
        "gurobi"
    )
    pred = np.array([2.0, 3.0])
    comp.setObj(pred)
    _, obj1 = comp.solve()
    comp._setFullObj(comp._fullCost(pred))
    _, obj2 = comp.solve()
    assert obj1 == pytest.approx(obj2, abs=1e-6)
    # an unambiguous full-length vector passes through the user-facing setObj
    comp.setObj(comp._fullCost(pred))
    _, obj3 = comp.solve()
    assert obj3 == pytest.approx(obj1, abs=1e-6)
    # the full-space protocol rejects predicted-length input
    with pytest.raises(ValueError):
        comp._setFullObj(pred)


@pytest.mark.parametrize("backend", _ALL)
def test_relax_keeps_added_constraints(backend):
    W = np.array([[3.0, 4, 3, 6, 4]])
    cap = np.array([9.0])
    x = dsl.Variable(5, vtype=EPO.BINARY)
    c = dsl.Parameter(5)
    comp = dsl.Problem(dsl.Maximize(c @ x), [W @ x <= cap]).compile(backend=backend, **_kw(backend))
    # a binding cut must survive the relaxation
    rel = comp.addConstr(np.ones(5), 1.0).relax()
    rel.setObj(np.ones(5))
    sol, _ = rel.solve()
    assert to_np(sol).sum() <= 1.0 + 1e-4


@pytest.mark.parametrize("backend", [*_ALL, pytest.param("mpax", marks=requires_mpax)])
def test_partial_prediction_solves(backend):
    # predicted cost on x, known cost on y; y is expensive so x is used
    x = dsl.Variable(2, lb=0, ub=1)
    y = dsl.Variable(2, lb=0, ub=1)
    c = dsl.Parameter(2)
    d = np.array([5.0, 5.0])
    comp = dsl.Problem(dsl.Minimize(c @ x + d @ y), [x[0] + y[0] >= 1, x[1] + y[1] >= 1]).compile(
        backend=backend, **_kw(backend)
    )
    comp.setObj(np.array([1.0, 1.0]))  # short predicted cost; setObj scatters it
    sol, obj = comp.solve()  # full: [x0, x1, y0, y1]
    atol = solver_atol(comp, exact=1e-6, first_order=1e-2)
    assert len(sol) == 4
    np.testing.assert_allclose(to_np(sol), [1, 1, 0, 0], atol=atol)
    assert obj == pytest.approx(2.0, abs=atol)  # full objective c @ x + d @ y


@pytest.mark.parametrize("backend", [*_BACKENDS, pytest.param("mpax", marks=requires_mpax)])
def test_objective_constant_in_solve(backend):
    # min c @ x + (x - 1) @ (x - 1) over [0,1]^2: analytic optimum -0.25 at [0.5, 1]
    x = dsl.Variable(2, lb=0, ub=1)
    c = dsl.Parameter(2)
    prob = dsl.Problem(dsl.Minimize(c @ x + (x - 1) @ (x - 1)), [x.sum() >= 0.0])
    comp = prob.compile(backend=backend, **_kw(backend))
    comp.setObj(np.array([1.0, -1.0]))
    sol, obj = comp.solve()
    atol = solver_atol(comp, exact=1e-3, first_order=1e-2)
    np.testing.assert_allclose(to_np(sol), [0.5, 1.0], atol=atol)
    assert obj == pytest.approx(-0.25, abs=atol)


@requires_mpax
def test_mpax_batch_dataset_includes_objective_constant():
    # the vmap batch path must add obj_offset like the per-instance solve
    from pyepo.data.dataset import optDataset

    x = dsl.Variable(2, lb=0, ub=1)
    c = dsl.Parameter(2)
    prob = dsl.Problem(dsl.Minimize(c @ x + (x - 1) @ (x - 1)), [x.sum() >= 0.0])
    comp = prob.compile(backend="mpax")
    costs = np.tile([1.0, -1.0], (3, 1)).astype(np.float32)
    ds = optDataset(comp, np.zeros((3, 2), np.float32), costs)
    np.testing.assert_allclose(ds.objs.numpy().ravel(), -0.25, atol=1e-2)


@pytest.mark.parametrize("backend", _ALL)
def test_full_prediction_fixed_cost_dataset_includes_offset(backend):
    # fixed-cost offset shifts the optimum
    from pyepo.data.dataset import optDataset

    x = dsl.Variable(3, vtype=EPO.BINARY)
    c = dsl.Parameter(3)
    d = np.array([5.0, 0.0, 0.0])
    comp = dsl.Problem(dsl.Minimize((c + d) @ x), [x.sum() >= 1]).compile(
        backend=backend, **_kw(backend)
    )
    feats = np.random.RandomState(0).rand(4, 3).astype(np.float32)
    costs = np.tile([1.0, 2.0, 3.0], (4, 1)).astype(np.float32)  # raw favors x0; (c+d) favors x1
    ds = optDataset(comp, feats, costs)
    np.testing.assert_allclose(np.asarray(ds.sols[0]), [0, 1, 0])
    assert float(ds.objs[0]) == pytest.approx(2.0)


@pytest.mark.parametrize("backend", _ALL)
def test_aux_variable_solves(backend):
    # y appears only in a constraint (no objective cost)
    x = dsl.Variable(2, lb=0, ub=1)
    y = dsl.Variable(1, lb=0, ub=1.5)
    c = dsl.Parameter(2)
    comp = dsl.Problem(dsl.Maximize(c @ x), [x.sum() - y <= 0]).compile(
        backend=backend, **_kw(backend)
    )
    comp.setObj([1.0, 1.0])
    sol, obj = comp.solve()  # full: [x0, x1, y]
    assert len(sol) == 3 and obj == pytest.approx(1.5)  # x.sum() <= y <= 1.5


@pytest.mark.parametrize(("kwarg", "value"), [("TimeLimit", 12.5), ("timelimit", 7.5)])
@pytest.mark.parametrize("backend", _BACKENDS)
def test_solver_params_silent_default(backend, kwarg, value):
    x = dsl.Variable(3, vtype=EPO.BINARY)
    c = dsl.Parameter(3)
    comp = dsl.Problem(dsl.Maximize(c @ x), [np.ones((1, 3)) @ x <= 2]).compile(
        backend=backend, **{kwarg: value}
    )

    def param(model, name):
        return getattr(model.Params, name) if backend == "gurobi" else model.getParam(name)

    silent = "OutputFlag" if backend == "gurobi" else "Logging"  # solver output flag
    assert param(comp._model, "TimeLimit") == value  # user param applied (canonical or raw)
    assert param(comp._model, silent) == 0  # silent by default
    assert param(comp.relax()._model, "TimeLimit") == value  # params survive relax


@pytest.mark.parametrize("backend", _BACKENDS)
def test_constraints_named(backend):
    x = dsl.Variable(2, vtype=EPO.BINARY)
    c = dsl.Parameter(2)
    comp = dsl.Problem(dsl.Maximize(c @ x), [np.ones((1, 2)) @ x <= 1]).compile(
        backend=backend, **_kw(backend)
    )
    if backend == "gurobi":  # COPT needs no explicit model update
        comp._model.update()
    names = [
        con.ConstrName if backend == "gurobi" else con.name for con in comp._model.getConstrs()
    ]
    assert any(n.startswith("c0") for n in names)  # constraints named c{i}


# ============================================================
# Generic backends vs the native reference
# ============================================================


@requires_gurobi
@pytest.mark.parametrize("backend", _GENERIC)
def test_generic_matches_native(backend):
    # the generic backend (open solver) solves the same MIP as native Gurobi
    W = np.array([[3.0, 4, 3, 6, 4], [4, 5, 2, 3, 5], [5, 4, 6, 2, 3]])
    cap = np.array([12.0, 10, 15])
    x = dsl.Variable(5, vtype=EPO.BINARY)
    c = dsl.Parameter(5)
    prob = dsl.Problem(dsl.Maximize(c @ x), [W @ x <= cap])
    gen = prob.compile(backend=backend, **_kw(backend))
    grb = prob.compile(backend="gurobi")
    rng = np.random.default_rng(0)
    for _ in range(20):
        cost = rng.standard_normal(5)
        gen.setObj(cost)
        sol_n, obj_n = gen.solve()
        grb.setObj(cost)
        sol_g, obj_g = grb.solve()
        assert obj_n == pytest.approx(obj_g, abs=1e-6)
        np.testing.assert_allclose(sol_n, sol_g, atol=1e-6)


# ============================================================
# MPAX backend (JAX PDHG; continuous LP / QP relaxation, vmap-batched on GPU).
# Overrides setObj / solve to keep the cost a device tensor. Gurobi is the
# native reference (continuous LP). First-order solver -> 1e-2 tolerance.
# ============================================================


@requires_mpax
@requires_gurobi
def test_mpax_matches_native_lp():
    # continuous LP: MPAX (PDHG) matches the native Gurobi LP objective
    W = np.array([[3.0, 4, 3, 6, 4], [4, 5, 2, 3, 5]])
    cap = np.array([9.0, 8.0])
    x = dsl.Variable(5, lb=0, ub=1)
    c = dsl.Parameter(5)
    prob = dsl.Problem(dsl.Maximize(c @ x), [W @ x <= cap])
    mpx = prob.compile(backend="mpax")
    grb = prob.compile(backend="gurobi")
    rng = np.random.default_rng(0)
    for _ in range(8):
        cost = rng.standard_normal(5).astype(np.float32)
        mpx.setObj(cost)
        _, obj_m = mpx.solve()
        grb.setObj(cost)
        _, obj_g = grb.solve()
        assert obj_m == pytest.approx(obj_g, abs=1e-2)


@requires_mpax
def test_mpax_torch_cost_returns_tensor():
    import torch

    # the value: a torch cost stays a device tensor through solve (DLPack path)
    x = dsl.Variable(3, lb=0, ub=1)
    c = dsl.Parameter(3)
    mpx = dsl.Problem(dsl.Maximize(c @ x), [x.sum() <= 2.0]).compile(backend="mpax")
    mpx.setObj(torch.ones(3))
    w, _ = mpx.solve()
    assert isinstance(w, torch.Tensor) and len(w) == 3


@requires_mpax
def test_mpax_setobj_batched_list_scatters_fixed_cost():
    # a batched Python-list cost dispatches on the cost dim, not the batch size
    x = dsl.Variable(2, lb=0, ub=1)
    c = dsl.Parameter(2)
    comp = dsl.Problem(dsl.Minimize((c + 1.0) @ x), [x.sum() >= 0.0]).compile(backend="mpax")
    comp.setObj([[1.0, -3.0]] * 3)  # full coefficients [2, -2] per row
    np.testing.assert_allclose(np.asarray(comp.c), [[2.0, -2.0]] * 3)


@requires_mpax
def test_mpax_addconstr():
    W = np.array([[3.0, 4, 3, 6, 4]])
    x = dsl.Variable(5, lb=0, ub=1)
    c = dsl.Parameter(5)
    mpx = dsl.Problem(dsl.Maximize(c @ x), [W @ x <= 9.0]).compile(backend="mpax")
    cut = mpx.addConstr([1, 1, 1, 0, 0], 1.0)  # cost-space cut (copy + G/h row)
    cut.setObj(np.ones(5, np.float32))
    sol, _ = cut.solve()
    assert to_np(sol)[:3].sum() <= 1 + 1e-2


# ============================================================
# Backends that cannot express a quadratic constraint
# ============================================================


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("ortools", marks=requires_ortools),  # pywraplp is LP / MIP only
        pytest.param("mpax", marks=requires_mpax),  # MPAX: quadratic objective only
    ],
)
def test_rejects_quadratic_constraint(backend):
    x = dsl.Variable(3, lb=0)
    c = dsl.Parameter(3)
    cov = np.eye(3)
    with pytest.raises(NotImplementedError):
        dsl.Problem(dsl.Maximize(c @ x), [x.sum() == 1, x @ cov @ x <= 1.0]).compile(
            backend=backend, **_kw(backend)
        )


# ============================================================
# Operators: inner product (@) vs elementwise (*), repr, params
# ============================================================


def test_inner_product_vs_elementwise():
    from pyepo.dsl.expression import ParametricObjective, ParametricVector

    x = dsl.Variable(4)
    c = dsl.Parameter(4)
    assert isinstance(c @ x, ParametricObjective)  # inner product -> scalar
    assert isinstance(c * x, ParametricVector)  # elementwise -> vector
    assert isinstance((c * x).sum(), ParametricObjective)  # reduced -> scalar


def test_elementwise_is_not_an_objective():
    x = dsl.Variable(4)
    c = dsl.Parameter(4)
    with pytest.raises(TypeError):
        dsl.Minimize(c * x)  # needs (c * x).sum() or c @ x


def test_sum_of_elementwise_equals_inner_product():
    x = dsl.Variable(4)
    c = dsl.Parameter(4)
    star = dsl.Problem(dsl.Minimize((c * x).sum()), [x.sum() == 1])
    at = dsl.Problem(dsl.Minimize(c @ x), [x.sum() == 1])
    assert list(star.c_pred_index) == list(at.c_pred_index) == [0, 1, 2, 3]


def test_inner_product_rejects_multidim():
    x = dsl.Variable((3, 3))
    c = dsl.Parameter((3, 3))
    with pytest.raises(TypeError):
        _ = c @ x  # 2-D must use (c * x).sum()


def test_problem_rejects_bare_constraint():
    x = dsl.Variable(3)
    c = dsl.Parameter(3)
    with pytest.raises(TypeError):
        dsl.Problem(dsl.Minimize(c @ x), x.sum() <= 1)  # constraints must be a list


def test_problem_repr():
    x = dsl.Variable(5, vtype=EPO.BINARY)
    c = dsl.Parameter(5)
    prob = dsl.Problem(dsl.Maximize(c @ x), [np.ones((1, 5)) @ x <= 2])
    text = repr(prob)
    assert "max" in text and "5 vars" in text and "cost dim=5" in text


def test_compile_rejects_unknown_backend():
    x = dsl.Variable(2)
    c = dsl.Parameter(2)

    with pytest.raises(NotImplementedError, match="DSL backend 'nope' is not supported"):
        dsl.Problem(dsl.Minimize(c @ x), [x.sum() >= 0]).compile("nope")


@requires_gurobi
class TestQuadObjectiveSolveOnly:
    """Quadratic objective term: compile warns, solving still works."""

    def _quad_problem(self):
        x = dsl.Variable(2, lb=0.0, ub=1.0)
        c = dsl.Parameter(2)
        return dsl.Problem(dsl.Minimize(c @ x + x @ np.eye(2) @ x), [x.sum() <= 2.0])

    def test_compile_warns_and_solves(self, caplog):
        with caplog.at_level(logging.WARNING, logger="pyepo.dsl.problem"):
            comp = self._quad_problem().compile(backend="gurobi")
        assert "solve-only" in caplog.text
        # min c'x + x'x over [0,1]^2 with c = 1 has optimum x = 0
        comp.setObj(np.array([1.0, 1.0]))
        sol, obj = comp.solve()
        np.testing.assert_allclose(to_np(sol), [0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(obj, 0.0, atol=1e-6)

    def test_linear_compile_does_not_warn(self, caplog):
        x = dsl.Variable(2, lb=0.0, ub=1.0)
        c = dsl.Parameter(2)
        prob = dsl.Problem(dsl.Minimize(c @ x), [x.sum() <= 2.0])
        with caplog.at_level(logging.WARNING, logger="pyepo.dsl.problem"):
            prob.compile(backend="gurobi")
        assert "solve-only" not in caplog.text
