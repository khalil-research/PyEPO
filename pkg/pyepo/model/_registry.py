"""Single source of truth for supported PyEPO solver backends."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class BackendSpec:
    """Import locations for one public backend name."""

    module: str
    compiler: str


BACKENDS: dict[str, BackendSpec] = {
    "gurobi": BackendSpec("pyepo.model.grb", "pyepo.model.grb.compile"),
    "copt": BackendSpec("pyepo.model.copt", "pyepo.model.copt.compile"),
    "pyomo": BackendSpec("pyepo.model.omo", "pyepo.model.omo.compile"),
    "ortools": BackendSpec("pyepo.model.ort", "pyepo.model.ort.compile"),
    "mpax": BackendSpec("pyepo.model.mpax", "pyepo.model.mpax.compile"),
}


def get_backend(backend: str) -> BackendSpec:
    """Return a backend specification or raise a stable user-facing error."""
    try:
        return BACKENDS[backend]
    except KeyError:
        raise ValueError(f"unknown backend {backend!r}; choose from {list(BACKENDS)}") from None


def problem_class(backend: str, name: str) -> type[Any]:
    """Resolve a built-in problem class from the selected backend."""
    cls = getattr(importlib.import_module(get_backend(backend).module), name, None)
    if cls is None:
        raise ValueError(f"this problem is not available on backend {backend!r}")
    return cls


def compile_problem(problem: Any, backend: str, **kwargs):
    """Compile a finalized DSL problem through its registered backend compiler."""
    compiler = importlib.import_module(get_backend(backend).compiler)
    return compiler.compileProblem(problem, **kwargs)
