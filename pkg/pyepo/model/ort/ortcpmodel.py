#!/usr/bin/env python
"""
Abstract optimization model based on Google OR-Tools CP-SAT
"""

from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING

import numpy as np

try:
    from ortools.sat.python import cp_model

    _HAS_ORTOOLS = True
except ImportError:
    _HAS_ORTOOLS = False

from pyepo import EPO
from pyepo.model._common import validate_constraint, validate_objective_shape
from pyepo.model.opt import optModel
from pyepo.utils import costToNumpy

if TYPE_CHECKING:
    import torch
    from typing_extensions import Self


class optOrtCpModel(optModel):
    """
    Abstract base class for OR-Tools CP-SAT (constraint programming) models.

    Subclasses implement ``_getModel`` to build a ``cp_model.CpModel`` and
    return ``(model, variables)``. CP-SAT is an **integer-only** solver, so
    float cost vectors are scaled internally (multiplied by ``_OBJ_SCALE``
    and cast to int) before being passed to the solver; the objective value
    returned by ``solve`` is rescaled back to the original units.

    As with the other non-Gurobi/non-COPT backends, ``modelSense`` is not
    auto-detected -- set ``self.modelSense = EPO.MAXIMIZE`` in ``_getModel``
    for maximization (default is minimization). CP-SAT does not support LP
    relaxation, so ``relax()`` raises ``RuntimeError``.

    Attributes:
        _model (cp_model.CpModel): underlying OR-Tools CP-SAT model
    """

    _OBJ_SCALE = 1_000_000

    def __init__(self) -> None:
        if not _HAS_ORTOOLS:
            raise ImportError(
                "OR-Tools is not installed. Please install ortools to use this feature."
            )
        self._objective_coefs: list[int] | None = None
        super().__init__()
        # cache ordered Var list for batched weighted_sum / per-Var Value() loop
        self._vars_list = list(self.x.values())

    def __repr__(self) -> str:
        return "optOrtCpModel " + self.__class__.__name__

    def setObj(self, c: np.ndarray | torch.Tensor | list) -> None:
        """
        A method to set the objective function

        Args:
            c: cost of objective function
        """
        validate_objective_shape(c, self.num_cost)
        # float64 so the scaling keeps full precision
        c = np.asarray(costToNumpy(c), dtype=np.float64)
        # scale float to int (round to match addConstr; truncation biases the objective)
        scaled = np.round(c * self._OBJ_SCALE).astype(np.int64).tolist()
        self._objective_coefs = scaled
        self._set_scaled_objective(scaled)

    def _set_scaled_objective(self, coefs: list[int]) -> None:
        """Set an already-scaled integer objective on the current CP-SAT model."""
        # C-level weighted sum avoids Python expression building per var
        obj_expr = cp_model.LinearExpr.weighted_sum(self._vars_list, coefs)
        if self.modelSense == EPO.MAXIMIZE:
            self._model.Maximize(obj_expr)
        else:
            self._model.Minimize(obj_expr)

    def solve(self) -> tuple[np.ndarray, float]:
        """
        A method to solve the model

        Returns:
            tuple: optimal solution (list) and objective value (float)
        """
        solver = cp_model.CpSolver()
        status = solver.Solve(self._model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise RuntimeError(
                f"Solver did not find a solution. Status: {solver.StatusName(status)}"
            )
        sol = np.fromiter(
            (solver.Value(v) for v in self._vars_list),
            dtype=np.float32,
            count=self.num_cost,
        )
        obj = solver.ObjectiveValue() / self._OBJ_SCALE
        return sol, obj

    def copy(self) -> Self:
        """
        A method to copy the model

        Returns:
            optModel: new copied model
        """
        new_model = copy(self)
        new_model._extra_constrs = list(self._extra_constrs)
        new_model._objective_coefs = (
            None if self._objective_coefs is None else list(self._objective_coefs)
        )
        # rebuild model from scratch
        new_model._model, new_model.x = new_model._getModel()
        new_model._vars_list = list(new_model.x.values())
        if new_model._objective_coefs is not None:
            new_model._set_scaled_objective(new_model._objective_coefs)
        # replay extra constraints
        for coefs, rhs in new_model._extra_constrs:
            new_model._add_scaled_constraint(coefs, rhs)
        return new_model

    def _add_scaled_constraint(self, coefs: list[int], rhs: int) -> None:
        lhs = cp_model.LinearExpr.WeightedSum(self._vars_list, coefs)
        self._model.Add(lhs <= rhs)

    def _restore_rebuild_constraints(self, constraints: tuple) -> Self:
        # These records are already quantized; a call to addConstr() would
        # scale them again, and converting back through float can lose bits.
        for coefs, rhs in constraints:
            self._add_scaled_constraint(coefs, rhs)
            self._extra_constrs.append((list(coefs), rhs))
        return self

    def addConstr(self, coefs: np.ndarray | torch.Tensor | list, rhs: float) -> Self:
        """
        A method to add a new constraint

        Args:
            coefs: coefficients of new constraint
            rhs: right-hand side of new constraint

        Returns:
            optModel: new model with the added constraint
        """
        rhs = validate_constraint(coefs, rhs, self.num_cost)
        coefs_np = costToNumpy(coefs).copy()
        # scale to int
        scale = self._OBJ_SCALE
        scaled_coefs = [round(float(c) * scale) for c in coefs_np]
        scaled_rhs = round(float(rhs) * scale)
        # copy
        new_model = self.copy()
        # store and add constraint
        new_model._extra_constrs.append((scaled_coefs, scaled_rhs))
        new_model._add_scaled_constraint(scaled_coefs, scaled_rhs)
        return new_model

    def relax(self) -> optOrtCpModel:
        """
        CP-SAT does not support LP relaxation.
        """
        raise RuntimeError("CP-SAT does not support LP relaxation.")
