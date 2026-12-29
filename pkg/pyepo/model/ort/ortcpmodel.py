#!/usr/bin/env python
"""
Abstract optimization model based on Google OR-Tools CP-SAT
"""

from __future__ import annotations

import math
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
    return ``(model, variables)``. Variables and constraints must be integer.
    Floating-point objectives are approximated internally; ``solve`` returns
    the objective value under the original costs. Fractional added constraints
    are rounded after scaling.

    As with the other non-Gurobi/non-COPT backends, ``modelSense`` is not
    auto-detected -- set ``self.modelSense = EPO.MAXIMIZE`` in ``_getModel``
    for maximization (default is minimization). CP-SAT does not support LP
    relaxation, so ``relax()`` raises ``RuntimeError``.

    Attributes:
        _model (cp_model.CpModel): underlying OR-Tools CP-SAT model
    """

    _CONSTR_SCALE = 1_000_000

    def __init__(self) -> None:
        if not _HAS_ORTOOLS:
            raise ImportError(
                "OR-Tools is not installed. Please install ortools to use this feature."
            )
        self._objective_coefs: list[float] | None = None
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
        # CP-SAT has a native floating objective; don't round costs to
        # multiples of 1e-6 before solving.
        coefs = np.asarray(costToNumpy(c, dtype=None), dtype=np.float64).tolist()
        self._set_objective(coefs)
        self._objective_coefs = coefs

    def _set_objective(self, coefs: list[float]) -> None:
        """Set a floating-point objective on the current CP-SAT model."""
        # A positive scaling leaves the optimum unchanged. Normalize only
        # small objectives: CP-SAT's native conversion uses absolute precision
        # and drop tolerances, which otherwise erase e.g. 1e-7 costs.
        magnitude = max(map(abs, coefs), default=0.0)
        if 0 < magnitude < 1:
            coefs = [c / magnitude for c in coefs]
        # WeightedSum (also available in OR-Tools 9.6) accepts float coefficients.
        obj_expr = cp_model.LinearExpr.WeightedSum(self._vars_list, coefs)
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
        # Don't report optimality just because the incumbent is within the
        # default absolute gap (1e-4) of the bound. Floating-point scaling
        # still limits the precision of the internal integer objective.
        solver.parameters.absolute_gap_limit = 0.0
        status = solver.Solve(self._model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise RuntimeError(
                f"Solver did not find a solution. Status: {solver.StatusName(status)}"
            )
        sol = np.fromiter(
            (solver.Value(v) for v in self._vars_list),
            dtype=np.float64,
            count=self.num_cost,
        )
        # Use the actual decision and unscaled costs, not an internally
        # approximated objective. A subclass may have its own initial
        # objective before setObj() is called.
        obj = (
            float(solver.ObjectiveValue())
            if self._objective_coefs is None
            else float(np.dot(self._objective_coefs, sol))
        )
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
            new_model._set_objective(new_model._objective_coefs)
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
        coefs_np = costToNumpy(coefs, dtype=None).copy()
        if np.issubdtype(coefs_np.dtype, np.integer) or np.equal(coefs_np, np.rint(coefs_np)).all():
            # The variables and the left-hand side are integer. Flooring rhs
            # is exact and avoids unnecessary scaling/overflow (in particular
            # for rounded objective coefficients in unambiguous regret).
            scaled_coefs = [int(c) for c in coefs_np]
            scaled_rhs = math.floor(rhs)
        else:
            # CP-SAT requires integer constraint coefficients.
            scale = self._CONSTR_SCALE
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
