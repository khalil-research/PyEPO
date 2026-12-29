"""Regression contracts for structural model rebuilds and solver workers."""

import pickle

import numpy as np
import pytest
from torch import nn
from torch.utils.data import DataLoader

from pyepo import EPO, dsl
from pyepo.data.dataset import optDataset
from pyepo.metric import regret
from pyepo.metric.metrics import SPOError, makeSkScorer
from pyepo.model import knapsackModel, tspModel, vrpModel
from pyepo.model.opt import optModel

from .conftest import requires_copt, requires_gurobi, requires_mpax, requires_ortools, to_np


class _CustomModel(optModel):
    """A solver-free custom model recording explicit user cuts."""

    modelSense = EPO.MAXIMIZE

    def __init__(self, size):
        self.size = size
        super().__init__()

    def _getModel(self):
        return None, list(range(self.size))

    def setObj(self, c):
        self.cost = np.asarray(c)

    def solve(self):
        candidates = np.array(np.meshgrid(*[[0, 1]] * self.size)).reshape(self.size, -1).T
        sols = [s for s in candidates if all(a @ s <= b for a, b in self._extra_constrs)]
        sol = max(sols, key=lambda s: self.cost @ s)
        return sol, float(self.cost @ sol)

    def addConstr(self, coefs, rhs):
        other = self.copy()
        other._extra_constrs.append((np.array(coefs, copy=True), rhs))
        return other


def _apply_cuts(model):
    return model.addConstr([1.0, 0.0, 0.0], 0.0).addConstr([0.0, 1.0, 0.0], 0.0)


def _assert_rebuilt(model, tol=1e-6):
    spec = pickle.loads(pickle.dumps(model.to_spec()))
    exported = spec.extra_constraints
    assert len(exported) == 2
    # Neither the spec nor the original model shares mutable constraints.
    exported[0][0][0] = 0.0
    rebuilt = spec.build()
    rebuilt._extra_constrs[0][0][0] = 0.0
    assert spec.extra_constraints[0][0][0] != 0.0
    assert model._extra_constrs[0][0][0] != 0.0

    for current in (model, model.copy(), model.rebuild(), spec.build()):
        assert len(current._extra_constrs) == 2
        # Only the third variable remains available; either lost cut changes the answer.
        current.setObj([4.0, 3.0, 2.0])
        sol, obj = current.solve()
        np.testing.assert_allclose(to_np(sol), [0, 0, 1], atol=tol)
        assert obj == pytest.approx(2.0, abs=tol)


def test_rebuild_custom_tracked_constraints():
    model = _apply_cuts(_CustomModel(3))
    _assert_rebuilt(model)


def test_rebuild_rejects_untracked_custom_add_constr():
    class Untracked(_CustomModel):
        def addConstr(self, coefs, rhs):
            other = self.copy()
            other.native_cut = (coefs, rhs)
            return other

    model = Untracked(2).addConstr([1, 0], 0)
    with pytest.raises(TypeError, match="Cannot reconstruct untracked constraints"):
        model.to_spec()


def test_rebuild_custom_config_can_capture_constraints():
    class Configured(_CustomModel):
        def __init__(self, size, cuts=()):
            self.cuts = cuts
            super().__init__(size)

        def addConstr(self, coefs, rhs):
            other = self.copy()
            other.cuts = (*self.cuts, (tuple(coefs), rhs))
            return other

        def get_config(self):
            return {"size": self.size, "cuts": self.cuts}

    model = Configured(2).addConstr([1, 0], 0)
    assert model.rebuild().cuts == (((1, 0), 0),)
    assert model.to_spec().extra_constraints == ()


def test_rebuild_rejects_tracked_constraints_without_replay():
    class Unsupported(_CustomModel):
        addConstr = optModel.addConstr

    model = Unsupported(2)
    model._extra_constrs.append((np.array([1, 0]), 0.0))
    with pytest.raises(TypeError, match="Cannot reconstruct tracked constraints"):
        model.to_spec()


_BACKENDS = [
    pytest.param("gurobi", marks=requires_gurobi),
    pytest.param("copt", marks=requires_copt),
    pytest.param("ortools", marks=requires_ortools),
    pytest.param("ortcp", marks=requires_ortools),
    pytest.param("mpax", marks=requires_mpax),
]


def _knapsack(backend):
    if backend == "ortcp":
        from pyepo.model.ort.knapsack import knapsackCpModel

        return knapsackCpModel(np.ones((1, 3), dtype=int), np.array([3]))
    return knapsackModel(np.ones((1, 3)), np.array([3]), backend=backend)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_rebuild_knapsack_preserves_all_cuts(backend):
    model = _apply_cuts(_knapsack(backend))
    _assert_rebuilt(model, tol=1e-2 if backend == "mpax" else 1e-6)
    if backend == "ortcp":
        # Ensure the already quantized rows were not scaled a second time.
        assert model.rebuild()._extra_constrs == model._extra_constrs


@pytest.mark.parametrize("backend", _BACKENDS[:3])
def test_rebuild_partial_dsl_preserves_full_space_cuts(backend):
    x = dsl.Variable(1, vtype=EPO.BINARY)
    y = dsl.Variable(2, vtype=EPO.BINARY)
    c = dsl.Parameter(1)
    model = dsl.Problem(dsl.Maximize(c @ x + np.array([3.0, 2.0]) @ y)).compile(backend)
    model = _apply_cuts(model)
    # The predicted dimension differs from the full constraint dimension.
    assert model.num_cost == 1
    rebuilt = model.rebuild()
    rebuilt.setObj([4.0])
    sol, obj = rebuilt.solve()
    np.testing.assert_allclose(to_np(sol), [0, 0, 1], atol=1e-6)
    assert obj == pytest.approx(2.0)


@requires_gurobi
@pytest.mark.parametrize("formulation", ["DFJ", "GG", "MTZ", "RCI", "VRP_MTZ"])
def test_rebuild_routing_copy_does_not_duplicate_cuts(formulation):
    if formulation in ("RCI", "VRP_MTZ"):
        model = vrpModel(
            5, [1, 1, 1, 1], 4, 1, formulation="RCI" if formulation == "RCI" else "MTZ"
        )
    else:
        model = tspModel(5, formulation=formulation)

    rows = np.eye(model.num_cost)[:2]
    model = model.addConstr(rows[0], 0.0).addConstr(rows[1], 0.0)
    model.setObj(np.ones(model.num_cost))
    for current in (model, model.copy(), model.rebuild()):
        current.setObj(np.ones(current.num_cost))
        sol, obj = current.solve()
        np.testing.assert_allclose(to_np(sol)[:2], [0, 0])
        assert obj == pytest.approx(5.0)
        assert len(current._extra_constrs) == 2


@pytest.mark.parametrize("backend", _BACKENDS[:1] + _BACKENDS[2:3])
@pytest.mark.slow
def test_regret_workers_preserve_user_cuts(backend):
    model = _apply_cuts(_knapsack(backend))
    costs = np.array([[4.0, 3.0, 2.0], [3.0, 4.0, 1.0]], dtype=np.float32)
    loader = DataLoader(optDataset(model, costs, costs), batch_size=2)
    single = regret(nn.Identity(), model, loader, processes=1)
    multi = regret(nn.Identity(), model, loader, processes=2)
    assert single == pytest.approx(0.0)
    assert multi == pytest.approx(single)


@pytest.mark.parametrize("backend", _BACKENDS[:1] + _BACKENDS[2:3])
def test_sklearn_scorer_preserves_user_cuts(backend):
    from sklearn.linear_model import LinearRegression

    model = _knapsack(backend).addConstr([1.0, 0.0, 0.0], 0.0)
    model = model.addConstr([1.0, 1.0, 1.0], 1.0)
    features = np.array([[0.0], [1.0], [2.0]])
    pred_cost = np.tile([10.0, 2.0, 1.0], (len(features), 1))
    true_cost = np.tile([10.0, 1.0, 3.0], (len(features), 1))
    estimator = LinearRegression().fit(features, pred_cost)
    scorer = makeSkScorer(model)
    expected = -SPOError(pred_cost, true_cost, model)
    # The extra rows forbid item 0 and force a single-item answer.
    assert expected == pytest.approx(-2.0 / 3.0)
    assert scorer(estimator, features, true_cost) == pytest.approx(expected)
