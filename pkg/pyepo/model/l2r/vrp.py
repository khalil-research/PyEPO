"""PyEPO CVRP model backed by the pretrained L2R neural solver.

The model keeps the standard PyEPO ``setObj`` / ``solve`` contract. It turns
the current edge-cost vector into a symmetric cost matrix, recovers 2D node
coordinates when needed, calls the standalone ``L2RSolver`` from the L2R
checkout, and strictly validates the returned routes before exposing a
binary edge-selection vector.
"""

from __future__ import annotations

import importlib
import logging
import math
import os
import sys
import threading
from numbers import Integral
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from pyepo.model.bases import vrpABBase
from pyepo.model.l2r.geometry import cost_to_coordinates
from pyepo.utils import costToNumpy

logger = logging.getLogger(__name__)

_L2R_COORD_TOLERANCE = 1e-6
_L2R_MODULE_NAMES = ("env", "inference", "model", "problem", "utils")
_L2R_IMPORT_LOCK = threading.RLock()
_L2R_MODULE_CACHE: Dict[str, Any] = {}


class L2RSolutionError(RuntimeError):
    """Raised when L2R heuristic inference fails to produce a feasible solution.

    This is a heuristic solver failure. It does not assert that the underlying
    CVRP instance has no feasible solution.
    """


def _load_l2r_inference(l2r_root: Path) -> Any:
    """Import ``inference`` from an L2R checkout without leaking generic names.

    L2R uses top-level packages named ``env``, ``model`` and ``problem``.
    Those names are temporarily hidden and restored around the import so they
    cannot shadow unrelated modules in the host process. The imported module
    object is cached; its classes keep references to the L2R submodules they
    imported.
    """
    root = str(l2r_root.resolve())
    with _L2R_IMPORT_LOCK:
        cached = _L2R_MODULE_CACHE.get(root)
        if cached is not None:
            return cached

        saved = {
            name: module
            for name, module in list(sys.modules.items())
            if name.split(".", 1)[0] in _L2R_MODULE_NAMES
        }
        for name in saved:
            sys.modules.pop(name, None)

        sys.path.insert(0, root)
        try:
            module = importlib.import_module("inference")
        except Exception as exc:
            raise ImportError(
                f"Failed to import L2R inference module from {root}: {exc}"
            ) from exc
        finally:
            for name in list(sys.modules):
                if name.split(".", 1)[0] in _L2R_MODULE_NAMES:
                    sys.modules.pop(name, None)
            sys.modules.update(saved)
            try:
                sys.path.remove(root)
            except ValueError:
                pass

        if not hasattr(module, "L2RSolver"):
            raise ImportError(
                f"L2R inference module from {root} does not define L2RSolver."
            )
        _L2R_MODULE_CACHE[root] = module
        return module


class L2RVRPModel(vrpABBase):
    """CVRP optimization model solved by the pretrained L2R network.

    The objective still follows the standard PyEPO contract: predicted costs
    are per undirected edge in ``self.edges`` order. Costs must be realizable
    as pairwise Euclidean distances in two dimensions (up to a uniform
    positive scale when fixed ``coords`` are supplied); otherwise solving
    raises a clear unsupported-cost error instead of modifying the objective.

    Optional configuration:
        l2r_path: Path to the L2R checkout containing ``inference.py``. When
            omitted, ``L2R_PATH``/``L2R_ROOT`` is consulted, then a sibling
            ``L2R`` directory next to this PyEPO checkout, then the bundled
            ``L2R`` directory inside the PyEPO root.
        checkpoint_path: L2R checkpoint. Defaults to
            ``<l2r_path>/pretrained/cvrp_best.pt``.
        device: Torch device string for L2R (default ``"cpu"``).
        coords: Optional fixed ``(num_nodes, 2)`` coordinates with the depot at
            index 0. They are used only if the current costs agree with their
            Euclidean distance matrix up to one uniform positive scale. In
            that case the cost-to-distance scale is absorbed by L2R's own
            coordinate normalization. Otherwise coordinates are recovered
            from the current cost matrix.
    """

    def __init__(
        self,
        num_nodes,
        demands,
        capacity,
        num_vehicle,
        l2r_path=None,
        checkpoint_path=None,
        device="cpu",
        coords=None,
    ):
        self.c = None
        self.C = None
        self._solver = None

        self._l2r_path = (
            None if l2r_path is None else str(Path(l2r_path).expanduser())
        )
        self._checkpoint_path = (
            None if checkpoint_path is None else str(Path(checkpoint_path).expanduser())
        )
        if device is None:
            raise ValueError("device must not be None.")
        self._device = str(device)
        if not self._device:
            raise ValueError("device must not be empty.")
        self._fixed_coords = self._validate_coords(coords, num_nodes)

        self.last_routes = None
        self.last_coords = None
        self.last_coordinate_source = None
        self.last_reconstruction_error = None
        self.last_fixed_coords_consistency_error = None

        super().__init__(
            num_nodes,
            demands,
            capacity,
            num_vehicle,
        )

    @staticmethod
    def _validate_coords(coords, num_nodes) -> np.ndarray | None:
        if coords is None:
            return None
        try:
            array = np.asarray(coords)
        except (TypeError, ValueError) as exc:
            raise ValueError("coords must be a numeric array of shape (num_nodes, 2).") from exc
        if array.shape != (num_nodes, 2):
            raise ValueError(
                f"coords must have shape ({num_nodes}, 2), got {array.shape}."
            )
        if (
            not np.issubdtype(array.dtype, np.number)
            or np.issubdtype(array.dtype, np.complexfloating)
        ):
            raise ValueError("coords must contain finite real numbers.")
        values = np.asarray(array, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("coords must contain only finite values.")
        return values.copy()

    def _getModel(self):

        self.edge_index = {
            edge: k
            for k, edge in enumerate(self.edges)
        }

        return None, self.edges

    def _reset_last_solution(self):
        self.last_routes = None
        self.last_coords = None
        self.last_coordinate_source = None
        self.last_reconstruction_error = None
        self.last_fixed_coords_consistency_error = None

    def setObj(self, c):

        c = np.asarray(costToNumpy(c, dtype=np.float64), dtype=float)

        if c.shape != (self.num_cost,):
            raise ValueError("Invalid cost dimension")

        if not np.isfinite(c).all():
            raise ValueError("Invalid cost values")

        self.c = c.copy()
        self._reset_last_solution()

        self.C = np.zeros(
            (self.num_nodes, self.num_nodes)
        )

        for k, (i, j) in enumerate(self.edges):

            self.C[i, j] = c[k]
            self.C[j, i] = c[k]

    def _resolve_l2r_root(self) -> Path:
        if self._l2r_path is not None:
            candidates = [Path(self._l2r_path)]
        else:
            candidates = []
            if self._checkpoint_path is not None:
                checkpoint = Path(self._checkpoint_path).expanduser()
                if checkpoint.is_absolute():
                    candidates.append(checkpoint.parent.parent)
                else:
                    cwd_checkpoint = Path.cwd() / checkpoint
                    if cwd_checkpoint.exists():
                        candidates.append(cwd_checkpoint.resolve().parent.parent)
            env_root = os.environ.get("L2R_PATH") or os.environ.get("L2R_ROOT")
            if env_root:
                candidates.append(Path(env_root).expanduser())
            # PyEPO / pkg / pyepo / model / l2r / vrp.py -> PyEPO root
            pyepo_root = Path(__file__).resolve().parents[4]
            candidates.append(pyepo_root.parent / "L2R")
            # Self-contained fallback: the L2R copy shipped inside this repo.
            candidates.append(pyepo_root / "L2R")

        tried: List[str] = []
        for candidate in candidates:
            path = candidate.expanduser()
            path = path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()
            tried.append(str(path))
            if (path / "inference.py").is_file():
                return path
        raise ValueError(
            "Unable to locate the L2R source directory containing inference.py. "
            "Pass l2r_path=... or set L2R_PATH. Tried: "
            + ", ".join(tried)
        )

    def _resolve_checkpoint_path(self, l2r_root: Path) -> Path:
        if self._checkpoint_path is not None:
            checkpoint = Path(self._checkpoint_path).expanduser()
            candidates = [checkpoint]
            if not checkpoint.is_absolute():
                candidates.append(l2r_root / checkpoint)
        else:
            candidates = []
            env_checkpoint = os.environ.get("L2R_CHECKPOINT")
            if env_checkpoint:
                candidates.append(Path(env_checkpoint).expanduser())
            candidates.append(l2r_root / "pretrained" / "cvrp_best.pt")

        tried: List[str] = []
        for candidate in candidates:
            path = candidate
            if not path.is_absolute():
                path = Path.cwd() / path
            path = path.resolve()
            tried.append(str(path))
            if path.is_file():
                return path
        raise FileNotFoundError(
            "Unable to find the L2R checkpoint. Pass checkpoint_path=... or set "
            "L2R_CHECKPOINT. Tried: " + ", ".join(tried)
        )

    def _get_solver(self):
        if self._solver is None:
            l2r_root = self._resolve_l2r_root()
            checkpoint = self._resolve_checkpoint_path(l2r_root)
            inference_module = _load_l2r_inference(l2r_root)
            try:
                self._solver = inference_module.L2RSolver(
                    checkpoint_path=checkpoint,
                    device=self._device,
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to initialize L2R solver from {checkpoint}: {exc}"
                ) from exc
        return self._solver

    @staticmethod
    def _fixed_coords_residual(matrix: np.ndarray, coords: np.ndarray) -> float:
        """Relative residual of C against one positive uniform scale of D(coords)."""
        delta = coords[:, None, :] - coords[None, :, :]
        distances = np.sqrt(np.sum(delta * delta, axis=2))
        upper = np.triu_indices(matrix.shape[0], k=1)
        cost_values = matrix[upper]
        distance_values = distances[upper]
        cost_norm = float(np.linalg.norm(cost_values))
        distance_sq = float(np.dot(distance_values, distance_values))
        if distance_sq == 0.0:
            return 0.0 if cost_norm == 0.0 else float("inf")
        scale = float(np.dot(cost_values, distance_values) / distance_sq)
        if not math.isfinite(scale) or scale <= 0.0:
            return float("inf")
        residual = float(np.linalg.norm(cost_values - scale * distance_values))
        if cost_norm > 0.0:
            return residual / cost_norm
        return residual

    def _resolve_coordinates(self):
        if self.C is None:
            raise ValueError("Call setObj first")
        matrix = np.asarray(self.C, dtype=np.float64)
        fixed_error = None
        if self._fixed_coords is not None:
            fixed_error = self._fixed_coords_residual(matrix, self._fixed_coords)
            if math.isfinite(fixed_error) and fixed_error <= _L2R_COORD_TOLERANCE:
                return (
                    self._fixed_coords.copy(),
                    "fixed",
                    fixed_error,
                    fixed_error,
                )
            logger.warning(
                "Provided coords do not match the current cost matrix up to a "
                "uniform positive scale (relative residual %s); recovering "
                "coordinates from the current cost matrix instead.",
                fixed_error,
            )
        coords, reconstruction_error = cost_to_coordinates(
            matrix,
            tolerance=_L2R_COORD_TOLERANCE,
            return_error=True,
        )
        return (
            coords,
            "cost_reconstruction",
            float(reconstruction_error),
            fixed_error,
        )

    def routes_to_x(self, routes):

        if not isinstance(routes, (list, tuple)):
            raise ValueError("L2R routes must be a list of routes")

        if len(routes) > self.num_vehicle:
            raise ValueError(
                f"Too many vehicles: L2R used {len(routes)} routes, "
                f"but the model allows {self.num_vehicle}."
            )

        x = np.zeros(self.num_cost, dtype=float)
        visited = []

        for route_index, route in enumerate(routes):
            if not isinstance(route, (list, tuple, np.ndarray)):
                raise ValueError(
                    f"Route {route_index} is not a sequence of node indices: {route!r}"
                )
            route_list = list(route)
            if not route_list:
                raise ValueError(f"Route {route_index} is empty")
            for node in route_list:
                if isinstance(node, (bool, np.bool_)) or not isinstance(
                    node, (Integral, np.integer)
                ):
                    raise ValueError(
                        f"Route {route_index} contains a non-integer node index: {node!r}"
                    )
            route_nodes = [int(node) for node in route_list]

            if route_nodes[0] != 0 or route_nodes[-1] != 0:
                raise ValueError(
                    f"Route {route_index} must start and end at depot 0: {route_nodes}"
                )

            if len(route_nodes) < 4:
                if len(route_nodes) == 3:
                    raise ValueError(
                        f"Route {route_index} is a single-customer route "
                        f"({route_nodes}); single-customer routes are not allowed."
                    )
                raise ValueError(
                    f"Route {route_index} must visit at least two customers: {route_nodes}"
                )

            customers = route_nodes[1:-1]

            if any(
                node <= 0 or node >= self.num_nodes
                for node in customers
            ):
                raise ValueError(
                    f"Route {route_index} contains an invalid customer index: {customers}"
                )

            if len(set(customers)) != len(customers):
                raise ValueError(
                    f"Route {route_index} visits a customer more than once: {customers}"
                )

            load = float(
                sum(float(self.demands[node - 1]) for node in customers)
            )

            if load > self.capacity + 1e-9:
                raise ValueError(
                    f"Route {route_index} exceeds vehicle capacity: "
                    f"load {load:g} > capacity {self.capacity:g}."
                )

            visited.extend(customers)

            for i, j in zip(route_nodes[:-1], route_nodes[1:]):

                if i == j:
                    raise ValueError(
                        f"Route {route_index} contains a self-loop at node {i}."
                    )

                edge = (min(i, j), max(i, j))

                x[self.edge_index[edge]] += 1.0

        if len(visited) != self.num_nodes - 1 or sorted(visited) != list(
            range(1, self.num_nodes)
        ):
            raise ValueError(
                "Every customer must be visited exactly once; got visits "
                f"{sorted(visited)} for customers 1..{self.num_nodes - 1}."
            )

        if not np.all((x == 0.0) | (x == 1.0)):
            raise ValueError(
                "Route edges produced a non-binary decision vector: each edge "
                "must be used 0 or 1 times."
            )

        return x

    def _run_l2r(self):

        if self.C is None:
            raise ValueError("Call setObj first")

        coords, source, reconstruction_error, fixed_error = self._resolve_coordinates()
        self.last_coords = coords.copy()
        self.last_coordinate_source = source
        self.last_reconstruction_error = reconstruction_error
        self.last_fixed_coords_consistency_error = fixed_error

        solver = self._get_solver()
        try:
            routes = solver.solve(
                coords,
                self.demands,
                self.capacity,
            )
        except Exception as exc:
            raise L2RSolutionError(
                "L2R inference failed for a "
                f"{self.num_nodes}-node instance: {exc}. This is a heuristic "
                "solver failure, not a proof that the CVRP instance is infeasible."
            ) from exc

        self.last_routes = routes
        return routes

    def solve(self):

        if self.c is None:
            raise ValueError("Call setObj first")

        routes = self._run_l2r()

        try:
            x = self.routes_to_x(routes)
        except ValueError as exc:
            raise L2RSolutionError(
                "L2R did not return a PyEPO-feasible CVRP solution: "
                f"{exc} This is a heuristic solver failure and does not imply "
                "that the CVRP instance is infeasible."
            ) from exc

        return x, float(self.c @ x)

    def _copy_objective_to(self, other):

        if self.c is not None:
            other.setObj(self.c)
