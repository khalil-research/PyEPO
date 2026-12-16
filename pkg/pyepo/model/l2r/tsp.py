"""PyEPO TSP model backed by the pretrained L2R neural solver.

The class implements the standard PyEPO ``setObj`` / ``solve`` contract and
uses the existing Classical MDS + uniform-stress implementation in this
package to turn a (possibly negative) TSP cost vector into 2D proxy
coordinates. Those coordinates are adapted to L2R's input convention and a
real pretrained L2R rollout produces a Hamiltonian tour. The returned
decision vector is checked strictly and its objective is evaluated with the
original cost vector, never with L2R's normalized proxy distances.
"""

from __future__ import annotations

import logging
import math
import os
from numbers import Integral
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from pyepo.model.bases import tspABBase
from pyepo.model.l2r.mds import _mds_embedding, refine_stress
from pyepo.model.l2r.tsp_inference import L2RTSPInference
from pyepo.model.l2r.vrp import L2RSolutionError
from pyepo.utils import costToNumpy

logger = logging.getLogger(__name__)


class L2RModel(tspABBase):
    """Symmetric complete-graph TSP solved approximately by L2R.

    The objective vector follows PyEPO's standard TSP layout: one cost per
    undirected edge in ``self.edges`` order (``i < j``). The model supports
    arbitrary finite costs, including negative ones produced by SPO+
    perturbations:

    - ``q' = q + b * 1`` with ``b = max(0, -min(q))`` is used only for the
      geometry stage. Every Hamiltonian tour has exactly ``num_nodes`` edges,
      so this uniform shift preserves the relative ordering of tours.
    - Classical MDS and uniform-stress refinement build 2D proxy coordinates
      from ``q'``'s symmetric cost matrix. Non-Euclidean costs therefore only
      yield an approximate proxy geometry.
    - The L2R network still searches using (normalized) Euclidean distances
      of those proxy coordinates; it is not a general non-metric TSP solver.

    The returned objective is always ``q @ x`` for the original ``q``. The L2R
    solver is loaded once in ``__init__`` and reused by subsequent ``solve``
    calls. This is a heuristic solver: a failed rollout or infeasible tour is
    reported as a solver failure, not as proof that the TSP instance has no
    feasible solution.
    """

    def __init__(
        self,
        num_nodes,
        *,
        l2r_path=None,
        checkpoint_path=None,
        device="cpu",
        mds_tolerance=1e-8,
        stress_max_iter=500,
        stress_tolerance=1e-9,
        skip_stress_tolerance=1e-10,
    ):
        self.c = None
        self.C = None
        self._solver = None
        self._l2r_root = None
        self._resolved_checkpoint = None
        self._reset_diagnostics()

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
        self._mds_tolerance = mds_tolerance
        self._stress_max_iter = stress_max_iter
        self._stress_tolerance = stress_tolerance
        self._skip_stress_tolerance = skip_stress_tolerance

        super().__init__(num_nodes)

        # Resolve the L2R checkout and load the pretrained networks once.
        self._l2r_root = self._resolve_l2r_root()
        self._resolved_checkpoint = self._resolve_checkpoint_path(self._l2r_root)
        try:
            self._solver = L2RTSPInference(
                self._resolved_checkpoint,
                l2r_root=self._l2r_root,
                device=self._device,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load the L2R TSP solver from {self._l2r_root}: {exc}"
            ) from exc

    def _getModel(self):
        self.edge_index = {
            edge: k for k, edge in enumerate(self.edges)
        }
        return None, self.edges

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
            # PyEPO / pkg / pyepo / model / l2r / tsp.py -> PyEPO root
            pyepo_root = Path(__file__).resolve().parents[4]
            candidates.append(pyepo_root.parent / "L2R")
            # Self-contained fallback: the L2R copy shipped inside this repo.
            candidates.append(pyepo_root / "L2R")

        tried: List[str] = []
        for candidate in candidates:
            path = candidate.expanduser()
            path = path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()
            tried.append(str(path))
            if (
                (path / "env" / "TSPEnv.py").is_file()
                and (path / "model" / "TSPModel.py").is_file()
            ):
                return path
        raise FileNotFoundError(
            "Could not find an L2R checkout containing env/TSPEnv.py and "
            f"model/TSPModel.py. Tried: {tried}. Pass l2r_path explicitly or "
            "set L2R_PATH."
        )

    def _resolve_checkpoint_path(self, l2r_root: Path) -> Path:
        env_checkpoint = os.environ.get("L2R_TSP_CHECKPOINT") or os.environ.get("L2R_CHECKPOINT")
        raw = self._checkpoint_path if self._checkpoint_path is not None else env_checkpoint
        if raw is not None:
            checkpoint = Path(raw).expanduser()
            if checkpoint.is_absolute():
                candidates = [checkpoint]
            else:
                candidates = [Path.cwd() / checkpoint, l2r_root / checkpoint]
        else:
            candidates = [l2r_root / "pretrained" / "tsp_best.pt"]

        tried: List[str] = []
        for candidate in candidates:
            path = candidate.resolve()
            tried.append(str(path))
            if path.is_file():
                return path
        raise FileNotFoundError(
            "L2R TSP checkpoint not found. Tried: "
            f"{tried}. Pass checkpoint_path explicitly or set L2R_TSP_CHECKPOINT."
        )

    def _reset_diagnostics(self) -> None:
        self.last_tour = None
        self.last_cost_vector = None
        self.last_cost_matrix = None
        self.last_shifted_cost_matrix = None
        self.last_cost_shift = None
        self.last_mds_kind = None
        self.last_mds_rank = None
        self.last_mds_is_psd = None
        self.last_initial_coords = None
        self.last_proxy_coords = None
        self.last_initial_stress = None
        self.last_final_stress = None
        self.last_stress_skipped = None
        self.last_normalization_offset = None
        self.last_normalization_scale = None
        self.last_model_coords = None
        self.last_l2r_input = None
        self.last_normalized_tour_distance = None
        self.last_decision_vector = None
        self.last_objective = None

    def setObj(self, c):
        try:
            costs = np.asarray(costToNumpy(c, dtype=np.float64), dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid cost values: expected a numeric 1D array.") from exc
        if costs.ndim != 1 or costs.shape[0] != self.num_cost:
            raise ValueError(
                f"Invalid cost dimension: expected ({self.num_cost},), got {costs.shape}."
            )
        if not np.isfinite(costs).all():
            raise ValueError("Invalid cost values: costs must be finite.")

        self.c = costs.copy()
        self._reset_diagnostics()
        self.C = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float64)
        for k, (i, j) in enumerate(self.edges):
            self.C[i, j] = costs[k]
            self.C[j, i] = costs[k]

    def _tour_to_edge_vector(self, tour: Any) -> np.ndarray:
        if not isinstance(tour, (list, tuple, np.ndarray)):
            raise ValueError("tour must be a node sequence")
        nodes = []
        for node in tour:
            if isinstance(node, (bool, np.bool_)) or not isinstance(node, (Integral, np.integer)):
                raise ValueError("tour node indices must be integers")
            nodes.append(int(node))
        if len(nodes) != self.num_nodes or sorted(nodes) != list(range(self.num_nodes)):
            raise ValueError(
                f"tour must visit each of the {self.num_nodes} nodes exactly once"
            )

        x = np.zeros(self.num_cost, dtype=np.float64)
        for index in range(self.num_nodes):
            a = nodes[index]
            b = nodes[(index + 1) % self.num_nodes]
            if a == b:
                raise ValueError("tour contains a self-loop")
            edge = (a, b) if a < b else (b, a)
            k = self.edge_index.get(edge)
            if k is None:
                raise ValueError(f"tour uses unknown edge {edge}")
            x[k] += 1.0

        if not np.isfinite(x).all() or not np.all((x == 0.0) | (x == 1.0)):
            raise ValueError("tour does not map to a binary edge vector")
        if int(np.count_nonzero(x)) != self.num_nodes:
            raise ValueError(
                f"a Hamiltonian tour must select exactly {self.num_nodes} edges"
            )

        adjacency = {node: [] for node in range(self.num_nodes)}
        for k, (i, j) in enumerate(self.edges):
            if x[k] == 1.0:
                adjacency[i].append(j)
                adjacency[j].append(i)
        if any(len(adjacency[node]) != 2 for node in range(self.num_nodes)):
            raise ValueError("every node in a Hamiltonian tour must have degree two")

        visited = [False] * self.num_nodes
        current = 0
        previous = -1
        for _ in range(self.num_nodes):
            if current == 0 and previous != -1:
                break
            if visited[current]:
                raise ValueError("tour contains a disconnected subtour")
            visited[current] = True
            neighbors = adjacency[current]
            nxt = neighbors[0] if neighbors[0] != previous else neighbors[1]
            previous, current = current, nxt
        if current != 0 or not all(visited):
            raise ValueError("selected edges do not form one Hamiltonian cycle")
        return x

    def solve(self):
        if self.c is None or self.C is None:
            raise ValueError("Objective has not been set; call setObj(c) first.")
        self._reset_diagnostics()

        num_nodes = self.num_nodes
        costs = self.c.copy()
        cost_matrix = self.C.copy()
        cost_shift = max(0.0, -float(np.min(costs)))
        geometry_matrix = cost_matrix.copy()
        if cost_shift > 0.0:
            # Shift only off-diagonal edge costs; the TSP matrix diagonal stays 0.
            geometry_matrix = geometry_matrix + cost_shift
            np.fill_diagonal(geometry_matrix, 0.0)

        try:
            initial_coords, mds_info = _mds_embedding(
                geometry_matrix, tolerance=self._mds_tolerance
            )
            stress_result = refine_stress(
                geometry_matrix,
                initial_coords,
                max_iter=self._stress_max_iter,
                tolerance=self._stress_tolerance,
                skip_tolerance=self._skip_stress_tolerance,
            )
        except Exception as exc:
            raise L2RSolutionError(
                "Failed to construct 2D proxy coordinates for the TSP instance: "
                f"{exc}"
            ) from exc

        proxy_coords = np.asarray(stress_result.coords, dtype=np.float64)
        if not np.isfinite(proxy_coords).all():
            raise L2RSolutionError("Stress refinement produced non-finite coordinates.")

        try:
            tour = self._solver.solve(proxy_coords)
        except Exception as exc:
            raise L2RSolutionError(
                "L2R TSP inference failed; this heuristic failure does not prove "
                f"that the TSP instance is infeasible: {exc}"
            ) from exc

        try:
            x = self._tour_to_edge_vector(tour)
        except ValueError as exc:
            raise L2RSolutionError(
                "L2R returned an infeasible TSP tour; this heuristic failure does "
                f"not prove that the TSP instance is infeasible: {exc}"
            ) from exc

        objective = float(np.dot(costs, x))
        if not math.isfinite(objective):
            raise L2RSolutionError("The original-cost objective is not finite.")

        self.last_tour = list(tour)
        self.last_cost_vector = costs
        self.last_cost_matrix = cost_matrix
        self.last_shifted_cost_matrix = geometry_matrix
        self.last_cost_shift = cost_shift
        self.last_mds_kind = mds_info["mds_kind"]
        self.last_mds_rank = mds_info["rank"]
        self.last_mds_is_psd = mds_info["is_psd"]
        self.last_initial_coords = initial_coords.copy()
        self.last_proxy_coords = proxy_coords
        self.last_initial_stress = float(stress_result.initial_stress)
        self.last_final_stress = float(stress_result.final_stress)
        self.last_stress_skipped = bool(stress_result.skipped)
        self.last_normalization_offset = self._solver.last_coordinate_offset.copy()
        self.last_normalization_scale = float(self._solver.last_coordinate_scale)
        self.last_model_coords = self._solver.last_model_coords.copy()
        self.last_l2r_input = self._solver.last_l2r_input
        self.last_normalized_tour_distance = float(self._solver.last_normalized_distance)
        self.last_decision_vector = x.copy()
        self.last_objective = objective

        logger.debug(
            "L2R TSP solved n=%d, shift=%.6g, mds=%s, stress %.6g -> %.6g",
            num_nodes,
            cost_shift,
            self.last_mds_kind,
            self.last_initial_stress,
            self.last_final_stress,
        )
        return x, objective
