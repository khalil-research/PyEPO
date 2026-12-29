#!/usr/bin/env python
"""
Abstract optimization model
"""

from __future__ import annotations

import functools
import inspect
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from pyepo import EPO

if TYPE_CHECKING:
    import numpy as np
    import torch
    from typing_extensions import Self

    from pyepo.EPO import ModelSense


@dataclass(frozen=True)
class _SnapshotFailure:
    """Marker retained during construction until a model is asked to rebuild."""

    type_name: str
    reason: str


def _snapshot(value):
    """Deep-copy a constructor argument without retaining unsafe references."""
    try:
        return deepcopy(value)
    except Exception as exc:  # noqa: BLE001 -- third-party solver objects vary
        return _SnapshotFailure(type(value).__qualname__, str(exc))


def _require_reconstructable(value) -> None:
    """Raise a useful error instead of leaking an original mutable reference."""
    if isinstance(value, _SnapshotFailure):
        raise TypeError(
            f"Cannot reconstruct a model: {value.type_name} cannot be deep-copied "
            f"({value.reason}). Override get_config()/from_config() with standalone values."
        )
    if isinstance(value, dict):
        for item in value.values():
            _require_reconstructable(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            _require_reconstructable(item)


def _snapshot_args(args: tuple, *, strict: bool = False) -> tuple:
    """Snapshot a tuple of positional constructor arguments."""
    result = tuple(_snapshot(v) for v in args)
    if strict:
        _require_reconstructable(result)
    return result


def _snapshot_config(config: dict, *, strict: bool = False) -> dict:
    """Snapshot a dict of keyword constructor arguments."""
    result = {k: _snapshot(v) for k, v in config.items()}
    if strict:
        _require_reconstructable(result)
    return result


@dataclass(frozen=True, init=False)
class ModelSpec:
    """Independent, serializable recipe for building a fresh optimization model.

    Models with constructor arguments that cannot be deep-copied must override
    :meth:`optModel.get_config` (and, when needed, ``from_config``) to return
    a standalone reconstruction configuration.
    Tracked user constraints are preserved; transient solver state is not.
    """

    model_type: type[optModel]
    _args: tuple
    _config: dict
    _extra_constraints: tuple

    def __init__(
        self,
        model_type: type[optModel],
        config: dict,
        args: tuple = (),
        *,
        extra_constraints: tuple = (),
    ) -> None:
        object.__setattr__(self, "model_type", model_type)
        object.__setattr__(self, "_args", _snapshot_args(args, strict=True))
        object.__setattr__(self, "_config", _snapshot_config(config, strict=True))
        object.__setattr__(
            self, "_extra_constraints", _snapshot_args(extra_constraints, strict=True)
        )

    @property
    def args(self) -> tuple:
        """Return an independent copy of positional constructor arguments."""
        return _snapshot_args(self._args, strict=True)

    @property
    def config(self) -> dict:
        """Return an independent copy of keyword constructor arguments."""
        return _snapshot_config(self._config, strict=True)

    @property
    def extra_constraints(self) -> tuple:
        """Return an independent copy of the tracked constraint replay data."""
        return _snapshot_args(getattr(self, "_extra_constraints", ()), strict=True)

    def build(self) -> optModel:
        """Build a fresh model with the same tracked constraints."""
        model = self.model_type.from_config(self.config, self.args)
        return model._restore_rebuild_constraints(self.extra_constraints)

    def validate_serializable(self) -> None:
        """Verify that Pathos workers can serialize this reconstruction recipe."""
        try:
            import dill

            dill.dumps(self)
        except Exception as exc:
            raise TypeError(
                "ModelSpec is not serializable for multiprocessing. Override "
                "get_config()/from_config() with standalone serializable values."
            ) from exc


def _capture_init_config(init, args, kwargs) -> tuple[tuple, dict]:
    """Flatten a constructor call into arguments that rebuild the model."""
    sig = inspect.signature(init)
    bound = sig.bind(None, *args, **kwargs)
    init_args = []
    config = {}
    # *args force positional capture
    has_extras = any(
        sig.parameters[name].kind is inspect.Parameter.VAR_POSITIONAL and value
        for name, value in bound.arguments.items()
    )
    for i, (name, value) in enumerate(bound.arguments.items()):
        # the first bound argument is self
        if i == 0:
            continue
        kind = sig.parameters[name].kind
        # Snapshot each argument. Unsupported values become a marker so model
        # construction still works, but rebuilding/multiprocessing fails early.
        if kind is inspect.Parameter.VAR_KEYWORD:
            config.update({k: _snapshot(v) for k, v in value.items()})
        elif kind is inspect.Parameter.VAR_POSITIONAL:
            init_args.extend(_snapshot(v) for v in value)
        elif kind is inspect.Parameter.POSITIONAL_ONLY or (
            kind is inspect.Parameter.POSITIONAL_OR_KEYWORD and has_extras
        ):
            init_args.append(_snapshot(value))
        else:
            config[name] = _snapshot(value)
    return tuple(init_args), config


class optModel(ABC):
    """
    Abstract base class for predict-then-optimize models.

    Subclasses wrap an optimization solver or algorithm with a unified
    ``_getModel`` / ``setObj`` / ``solve`` / ``num_cost`` interface that
    ``pyepo.func`` modules call during training. Concrete backends are
    provided for GurobiPy (``optGrbModel``), Pyomo (``optOmoModel``),
    COPT (``optCoptModel``), OR-Tools (``optOrtModel`` / ``optOrtCpModel``),
    and MPAX (``optMpaxModel``); subclass ``optModel`` directly to integrate
    any other solver or algorithm.

    The default objective sense is minimization; set
    ``self.modelSense = EPO.MAXIMIZE`` in ``_getModel`` or ``__init__`` for
    maximization problems (some backends, e.g. Gurobi and COPT, detect this
    automatically from the underlying solver model).

    Attributes:
        _model (optimization model): underlying solver model object
        modelSense (ModelSense): EPO.MINIMIZE (default) or EPO.MAXIMIZE
    """

    modelSense: ModelSense = EPO.MINIMIZE
    # populated by problem-level bases (shortestPathBase / tspABBase) or _getModel
    arcs: list
    _cost_vars: list
    _has_untracked_constraints: bool = False

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        # A custom addConstr that uses automatic constructor capture must also
        # track its structural changes. Otherwise a later worker rebuild would
        # quietly ignore constraints that were only added to the solver.
        if (
            "addConstr" in cls.__dict__
            and cls.addConstr is not optModel.addConstr
            and cls.get_config is optModel.get_config
        ):
            user_add_constr = cls.addConstr

            @functools.wraps(user_add_constr)
            def _checked_add_constr(self, *args, **kwargs):
                previous_count = len(getattr(self, "_extra_constrs", ()))
                model = user_add_constr(self, *args, **kwargs)
                if (
                    isinstance(model, optModel)
                    and type(model).get_config is optModel.get_config
                    and len(getattr(model, "_extra_constrs", ())) <= previous_count
                ):
                    model._has_untracked_constraints = True
                return model

            cls.addConstr = _checked_add_constr

        # Only wrap subclasses that define their own __init__ and use the
        # default reconstruction config. Custom get_config implementations may
        # intentionally accept objects that are not deepcopyable/rebuildable.
        if "__init__" not in cls.__dict__ or "get_config" in cls.__dict__:
            return
        user_init = cls.__init__

        @functools.wraps(user_init)
        def _init_capturing(self, *args, **kwargs):
            # record only the outermost call; nested super().__init__ leaves it intact
            if "_init_config" not in self.__dict__:
                self._init_args, self._init_config = _capture_init_config(user_init, args, kwargs)
            user_init(self, *args, **kwargs)

        cls.__init__ = _init_capturing

    def __init__(self) -> None:
        # Cache for models whose solver variables do not map one-to-one to
        # predicted costs (for example directed TSP/VRP formulations).
        # It must be instance-local because concrete builders mutate it.
        self._cost_vars: list = []
        # explicit user constraints tracked for replay on rebuild / relax;
        # solver-generated cuts belong to solver state, not this list.
        self._extra_constrs: list = []
        self._model, self.x = self._getModel()

    def __repr__(self) -> str:
        return "optModel " + self.__class__.__name__

    def get_config(self) -> dict:
        """Return the constructor configuration for this model."""
        return _snapshot_config(self.__dict__.get("_init_config", {}), strict=True)

    @classmethod
    def from_config(cls, config: dict, args: tuple = ()) -> Self:
        """Build a model from a configuration produced by ``get_config``."""
        return cls(*_snapshot_args(args, strict=True), **_snapshot_config(config, strict=True))

    def to_spec(self) -> ModelSpec:
        """Return a serializable rebuild recipe, including tracked user constraints."""
        if getattr(self, "_has_untracked_constraints", False):
            raise TypeError(
                "Cannot reconstruct untracked constraints from addConstr(). "
                "Track explicit rows or override get_config()/from_config() "
                "with the updated model structure."
            )
        constraints = tuple(getattr(self, "_extra_constrs", ()))
        if (
            constraints
            and type(self).addConstr is optModel.addConstr
            and type(self)._restore_rebuild_constraints is optModel._restore_rebuild_constraints
        ):
            raise TypeError(
                "Cannot reconstruct tracked constraints. Implement addConstr() "
                "or override _restore_rebuild_constraints()."
            )
        return ModelSpec(
            type(self),
            self.get_config(),
            self.__dict__.get("_init_args", ()),
            extra_constraints=constraints,
        )

    def _restore_rebuild_constraints(self, constraints: tuple) -> optModel:
        """Replay tracked constraints on a freshly constructed model."""
        model: optModel = self
        for coefs, rhs in constraints:
            try:
                model = model.addConstr(coefs, rhs)
            except NotImplementedError as exc:
                raise TypeError(
                    "Cannot reconstruct tracked constraints. Implement addConstr() "
                    "or override _restore_rebuild_constraints()."
                ) from exc
            if not isinstance(model, type(self)):
                raise TypeError("addConstr() must return a model of the same type for rebuild.")
        return model

    def rebuild(self) -> Self:
        """Build a fresh model preserving configuration and tracked user constraints."""
        return cast("Self", self.to_spec().build())

    @property
    def num_cost(self) -> int:
        """
        number of costs to be predicted
        """
        return len(self.x)

    @abstractmethod
    def _getModel(self) -> tuple:
        """
        An abstract method to build a model from an optimization solver

        Returns:
            tuple: optimization model and variables
        """
        raise NotImplementedError

    @abstractmethod
    def setObj(self, c: np.ndarray | torch.Tensor | list) -> None:
        """
        An abstract method to set the objective function

        Args:
            c: cost of objective function
        """
        raise NotImplementedError

    @abstractmethod
    def solve(self) -> tuple[np.ndarray | torch.Tensor | list, float]:
        """
        An abstract method to solve the model

        Returns:
            tuple: optimal solution (list) and objective value (float)
        """
        raise NotImplementedError

    @property
    def c_pred_index(self) -> np.ndarray | None:
        """Variable positions the predicted cost lands on, or ``None`` when every variable is predicted (the default)."""
        return None

    def _fullCost(self, pred_cost):
        """The full objective coefficient for a predicted cost; identity by default, overridden under partial prediction."""
        return pred_cost

    def _setFullObj(self, c: np.ndarray | torch.Tensor | list) -> None:
        """Set the objective from full-space coefficients; alias of ``setObj`` unless overridden under partial prediction."""
        self.setObj(c)

    def copy(self) -> Self:
        """
        A method to copy the model

        Returns:
            optModel: new copied model
        """
        return deepcopy(self)

    def addConstr(self, coefs: np.ndarray | torch.Tensor | list, rhs: float) -> Self:
        """
        A method to add a new constraint. Subclasses should override.

        For rebuilds, copy ``(coefs, rhs)`` into ``_extra_constrs`` or capture the new
        structure in ``get_config``, not both.

        Args:
            coefs: coefficients of the new constraint
            rhs: right-hand side of new constraint

        Returns:
            optModel: new model with the added constraint
        """
        raise NotImplementedError

    def relax(self) -> optModel:
        """
        A method to relax the MIP model. Subclasses should override.
        """
        raise NotImplementedError("Method 'relax' is not implemented.")
