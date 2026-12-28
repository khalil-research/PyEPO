#!/usr/bin/env python
"""Small controlled SPO+ experiment for the geometry-adapted L2R CVRP solver.

Run from the PyEPO root:
    .venv\\Scripts\\python.exe experiments\\spo_plus_experiment.py

The experiment uses a fixed small CVRP8 instance family.  For each instance,
five scalar features parameterise five fixed 2D spatial-deformation modes of a
fixed eight-node layout; the true edge costs are the pairwise Euclidean
distances of the resulting 2D points.  All three learned predictors therefore
see the same data, labels, initial weights, and training configuration.

The three groups are:
  A. MSE + Linear Predictor (no solver during training)
  B. SPO+ + Exact CVRP (subset/Held-Karp dynamic programming)
  C. SPO+ + Geometry-Adapted L2R CVRP (existing cost inversion + repair)

This is a small integration check, not a performance benchmark.  Each
perturbed SPO+ cost is solved on the original CVRP feasible region; negative
and non-Euclidean predicted/perturbed costs are handled explicitly by the
existing CVRP potential shift and MDS + Stress pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from pyepo.func.surrogate import SPOPlus
from pyepo.model.bases import vrpABBase
from pyepo.model.l2r.pipeline import solve_cvrp_from_model
from pyepo.model.l2r.vrp import L2RVRPModel
from pyepo.utils import costToNumpy

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "experiments" / "spo_plus_config.json"
DEFAULT_OUTPUT = ROOT / "experiments" / "results"

# Fixed base layout for CVRP8 (depot at node 0, seven customers).
BASE_COORDS = np.array(
    [
        [0.50, 0.50],
        [0.12, 0.85],
        [0.35, 0.20],
        [0.80, 0.18],
        [0.92, 0.78],
        [0.58, 0.72],
        [0.15, 0.48],
        [0.72, 0.45],
    ],
    dtype=np.float64,
)

INF = float("inf")


# ---------------------------------------------------------------------------
# Configuration and data
# ---------------------------------------------------------------------------


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    required = ["seed", "data", "predictor", "training", "geometry", "l2r", "evaluation", "experiments"]
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"missing config keys: {missing}")
    data = cfg["data"]
    if int(data["num_features"]) != 5:
        raise ValueError("this feature scheme requires num_features == 5")
    if int(data["num_customers"]) != int(data["num_nodes"]) - 1:
        raise ValueError("num_customers must equal num_nodes - 1")
    if int(data["num_nodes"]) != len(BASE_COORDS):
        raise ValueError(f"this generator is fixed to num_nodes == {len(BASE_COORDS)}")
    demands = [float(v) for v in data["demands"]]
    if len(demands) != int(data["num_customers"]):
        raise ValueError("demands must have num_customers entries")
    if any(v < 0 for v in demands) or any(v > float(data["capacity"]) for v in demands):
        raise ValueError("each demand must be in [0, capacity]")
    if sum(demands) > float(data["capacity"]) * int(data["num_vehicle"]):
        raise ValueError("total demand exceeds aggregate vehicle capacity")
    if data["feature_scheme"] != "spatial_basis_v1":
        raise ValueError("unsupported feature_scheme")
    if cfg["training"]["optimizer"] != "adam":
        raise ValueError("only Adam is configured for this experiment")
    seen = set()
    for exp in cfg["experiments"]:
        if exp["id"] in seen:
            raise ValueError(f"duplicate experiment id: {exp['id']}")
        seen.add(exp["id"])
        if exp["loss"] not in {"mse", "spo_plus"}:
            raise ValueError(f"unsupported loss: {exp['loss']}")
        if exp["solver"] not in {"none", "exact", "l2r"}:
            raise ValueError(f"unsupported solver: {exp['solver']}")
        if exp["loss"] == "mse" and exp["solver"] != "none":
            raise ValueError("MSE group must not use a solver during training")
        if exp["loss"] == "spo_plus" and exp["solver"] == "none":
            raise ValueError("SPO+ group requires a solver")


def pairwise_distances(coords: np.ndarray) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float64)
    delta = coords[:, None, :] - coords[None, :, :]
    distances = np.sqrt(np.sum(delta * delta, axis=2))
    np.fill_diagonal(distances, 0.0)
    return distances


def edge_list(num_nodes: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(num_nodes) for j in range(i + 1, num_nodes)]


def spatial_basis(num_nodes: int) -> np.ndarray:
    """Return five fixed (num_nodes, 2) spatial deformation modes."""
    t = np.linspace(-1.0, 1.0, num_nodes, dtype=np.float64)
    idx = np.arange(num_nodes)
    basis = np.zeros((5, num_nodes, 2), dtype=np.float64)
    basis[0, :, 0] = 0.18 * t
    basis[1, :, 1] = 0.18 * t
    sign = np.where(idx % 2 == 0, 1.0, -1.0)
    basis[2, :, 0] = 0.12 * sign
    basis[3, :, 1] = 0.12 * sign
    phase = 2.0 * np.pi * idx / float(num_nodes)
    basis[4, :, 0] = 0.10 * np.cos(phase)
    basis[4, :, 1] = 0.10 * np.sin(phase)
    return basis


def generate_dataset(cfg: dict[str, Any]) -> dict[str, Any]:
    data = cfg["data"]
    num_nodes = int(data["num_nodes"])
    num_features = int(data["num_features"])
    sizes = {
        "train": int(data["train_size"]),
        "val": int(data["val_size"]),
        "test": int(data["test_size"]),
    }
    total = sum(sizes.values())
    rng = np.random.default_rng(int(cfg["seed"]))
    features = rng.uniform(-1.0, 1.0, size=(total, num_features))
    basis = spatial_basis(num_nodes)
    coords = BASE_COORDS[None, :, :] + np.einsum("dk,kij->dij", features, basis)
    upper = np.triu_indices(num_nodes, k=1)
    costs = np.empty((total, upper[0].size), dtype=np.float64)
    for i in range(total):
        costs[i] = pairwise_distances(coords[i])[upper]

    start = 0
    splits: dict[str, np.ndarray] = {}
    for name in ("train", "val", "test"):
        stop = start + sizes[name]
        splits[name] = np.arange(start, stop, dtype=np.int64)
        start = stop
    return {
        "features": features,
        "costs": costs,
        "coords": coords,
        "splits": splits,
        "edges": edge_list(num_nodes),
        "demands": np.asarray(data["demands"], dtype=np.float64),
        "capacity": float(data["capacity"]),
        "num_vehicle": int(data["num_vehicle"]),
        "num_nodes": num_nodes,
    }


# ---------------------------------------------------------------------------
# Exact CVRP solver (same feasible region as the PyEPO CVRP models)
# ---------------------------------------------------------------------------


def _held_karp_subset_routes(
    cost_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Route costs for every customer subset, using depot 0.

    This is the standard O(n^2 2^n) Held-Karp DP over customer masks.  The
    resulting route table is then used by the set-partitioning DP.
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    n = cost.shape[0] - 1
    size = 1 << n
    dp = np.full((size, n), INF, dtype=np.float64)
    parent = np.full((size, n), -1, dtype=np.int64)
    for j in range(n):
        dp[1 << j, j] = cost[0, j + 1]
    for mask in range(1, size):
        for j in range(n):
            if not (mask & (1 << j)):
                continue
            prev = mask ^ (1 << j)
            if prev == 0:
                continue
            values = dp[prev] + cost[1:, j + 1]
            k = int(np.argmin(values))
            if values[k] < dp[mask, j]:
                dp[mask, j] = values[k]
                parent[mask, j] = k
    route_cost = np.full(size, INF, dtype=np.float64)
    route_last = np.full(size, -1, dtype=np.int64)
    for mask in range(1, size):
        if mask.bit_count() < 2:
            continue
        values = dp[mask] + cost[1:, 0]
        k = int(np.argmin(values))
        if np.isfinite(values[k]):
            route_cost[mask] = float(values[k])
            route_last[mask] = k
    return dp, parent, route_cost, route_last


def exact_cvrp_solution(
    cost_matrix: np.ndarray,
    demands: Sequence[float],
    capacity: float,
    num_vehicle: int,
    edges: Sequence[tuple[int, int]],
) -> tuple[list[list[int]], np.ndarray, float]:
    """Solve small CVRP exactly.

    Feasible routes contain at least two customers (the PyEPO CVRP
    convention), satisfy the capacity constraint, and the number of routes is
    at most num_vehicle.  Costs may be negative or non-Euclidean; no metric
    assumption is made.
    """
    cost = np.asarray(cost_matrix, dtype=np.float64)
    demands_array = np.asarray(demands, dtype=np.float64)
    n = cost.shape[0] - 1
    if cost.shape != (n + 1, n + 1) or demands_array.shape != (n,):
        raise ValueError("cost matrix / demands shape mismatch")
    if n < 2:
        raise ValueError("exact CVRP requires at least two customers")
    if int(num_vehicle) < 1:
        raise ValueError("num_vehicle must be positive")

    size = 1 << n
    demand_sum = np.zeros(size, dtype=np.float64)
    for mask in range(1, size):
        bit = mask & -mask
        j = bit.bit_length() - 1
        demand_sum[mask] = demand_sum[mask ^ bit] + demands_array[j]

    _, parent, route_cost, route_last = _held_karp_subset_routes(cost)
    route_cost = route_cost.copy()
    for mask in range(1, size):
        if route_cost[mask] == INF:
            continue
        if demand_sum[mask] > float(capacity) + 1e-9 or mask.bit_count() < 2:
            route_cost[mask] = INF

    @lru_cache(maxsize=None)
    def best(rem: int, vehicles_left: int) -> tuple[float, tuple[int, ...]]:
        if rem == 0:
            return 0.0, ()
        if vehicles_left <= 0 or rem.bit_count() < 2:
            return INF, ()
        first = rem & -rem
        sub = rem
        best_value = INF
        best_choice: tuple[int, ...] = ()
        while sub:
            if (sub & first) and route_cost[sub] < INF:
                rest = rem ^ sub
                if rest == 0:
                    candidate = float(route_cost[sub])
                    choice: tuple[int, ...] = (sub,)
                elif vehicles_left > 1 and rest.bit_count() >= 2:
                    tail_value, tail_choice = best(rest, vehicles_left - 1)
                    if np.isfinite(tail_value):
                        candidate = float(route_cost[sub] + tail_value)
                        choice = (sub,) + tail_choice
                    else:
                        candidate = INF
                        choice = ()
                else:
                    candidate = INF
                    choice = ()
                if candidate < best_value - 1e-12:
                    best_value = candidate
                    best_choice = choice
            sub = (sub - 1) & rem
        return best_value, best_choice

    full_mask = size - 1
    best_value, masks = best(full_mask, int(num_vehicle))
    if not np.isfinite(best_value):
        raise RuntimeError("exact CVRP found no feasible solution on its feasible region")

    def reconstruct(mask: int) -> list[int]:
        last = int(route_last[mask])
        current_mask = mask
        reverse: list[int] = []
        while last != -1:
            reverse.append(last + 1)
            previous = int(parent[current_mask, last])
            current_mask ^= 1 << last
            last = previous
        return [0] + reverse[::-1] + [0]

    routes = [reconstruct(int(mask)) for mask in masks]
    edge_lookup = {(i, j): index for index, (i, j) in enumerate(edges)}
    usage = np.zeros(len(edges), dtype=np.float64)
    computed_cost = 0.0
    for route in routes:
        for a, b in zip(route, route[1:]):
            key = (a, b) if a < b else (b, a)
            usage[edge_lookup[key]] += 1.0
            computed_cost += float(cost[a, b])
    if not np.all((usage == 0.0) | (usage == 1.0)):
        raise RuntimeError("exact CVRP produced a non-binary edge-usage vector")
    if abs(computed_cost - best_value) > 1e-7 * max(1.0, abs(best_value)):
        raise RuntimeError("exact CVRP route cost and subset-DP value disagree")
    validate_feasible_routes(routes, demands_array, capacity, num_vehicle, n)
    return routes, usage, float(computed_cost)


def validate_feasible_routes(
    routes: Sequence[Sequence[int]],
    demands: np.ndarray,
    capacity: float,
    num_vehicle: int,
    num_customers: int,
) -> None:
    """Strictly validate the configured PyEPO CVRP feasible region."""
    if len(routes) > int(num_vehicle):
        raise RuntimeError("route count exceeds num_vehicle")
    seen: list[int] = []
    for route in routes:
        if len(route) < 4 or route[0] != 0 or route[-1] != 0:
            raise RuntimeError("each route needs >=2 customers and depot endpoints")
        if any(node == 0 for node in route[1:-1]):
            raise RuntimeError("a route revisits the depot internally")
        customers = [int(node) for node in route[1:-1]]
        if any(node < 1 or node > num_customers for node in customers):
            raise RuntimeError("route contains an invalid customer index")
        if len(set(customers)) != len(customers):
            raise RuntimeError("a route repeats a customer")
        load = float(sum(demands[node - 1] for node in customers))
        if load > float(capacity) + 1e-9:
            raise RuntimeError("route exceeds vehicle capacity")
        seen.extend(customers)
    if sorted(seen) != list(range(1, num_customers + 1)):
        raise RuntimeError("routes do not cover every customer exactly once")


class ExactCVRPModel(vrpABBase):
    """PyEPO optModel wrapper around the small exact CVRP DP."""

    def __init__(
        self,
        num_nodes: int,
        demands: list[float] | np.ndarray,
        capacity: float,
        num_vehicle: int,
    ) -> None:
        self.c: np.ndarray | None = None
        self.C: np.ndarray | None = None
        self.solve_count = 0
        self.solve_time_total = 0.0
        self.last_routes: list[list[int]] | None = None
        super().__init__(num_nodes, demands, capacity, num_vehicle)

    def _getModel(self) -> tuple[None, list[tuple[int, int]]]:
        return None, self.edges

    def setObj(self, c: Any) -> None:
        values = np.asarray(costToNumpy(c, dtype=np.float64), dtype=np.float64)
        if values.shape != (self.num_cost,):
            raise ValueError("invalid cost dimension")
        if not np.isfinite(values).all():
            raise ValueError("cost vector contains non-finite values")
        self.c = values.copy()
        matrix = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float64)
        for index, (i, j) in enumerate(self.edges):
            matrix[i, j] = values[index]
            matrix[j, i] = values[index]
        self.C = matrix

    def _addExtraConstr(self, coefs, rhs) -> None:
        raise NotImplementedError("exact small solver does not support extra constraints")

    def solve(self) -> tuple[np.ndarray, float]:
        if self.c is None or self.C is None:
            raise ValueError("Call setObj first")
        start = time.perf_counter()
        routes, solution, routed_cost = exact_cvrp_solution(
            self.C, self.demands, self.capacity, self.num_vehicle, self.edges
        )
        elapsed = time.perf_counter() - start
        self.solve_count += 1
        self.solve_time_total += elapsed
        objective = float(self.c @ solution)
        if not math.isclose(objective, routed_cost, rel_tol=1e-9, abs_tol=1e-9):
            raise RuntimeError("exact solver objective mismatch")
        self.last_routes = routes
        return solution, objective


# ---------------------------------------------------------------------------
# Geometry-adapted L2R optModel wrapper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeometryConfig:
    edm_tolerance: float
    stress_max_iter: int
    stress_ftol: float
    stress_skip_tolerance: float

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "GeometryConfig":
        geometry = cfg["geometry"]
        values = cls(
            edm_tolerance=float(geometry["edm_tolerance"]),
            stress_max_iter=int(geometry["stress_max_iter"]),
            stress_ftol=float(geometry["stress_ftol"]),
            stress_skip_tolerance=float(geometry["stress_skip_tolerance"]),
        )
        if values.stress_max_iter < 1:
            raise ValueError("stress_max_iter must be positive")
        return values


class GeometryCVRPModel(L2RVRPModel):
    """PyEPO model whose solve() uses the existing CVRP geometry pipeline."""

    def __init__(
        self,
        num_nodes: int,
        demands: list[float] | np.ndarray,
        capacity: float,
        num_vehicle: int,
        *,
        geometry: GeometryConfig,
        repair: bool = True,
        device: str = "cpu",
        l2r_path: Any = None,
        checkpoint_path: Any = None,
    ) -> None:
        self._geometry = geometry
        self._repair = bool(repair)
        self.solve_count = 0
        self.solve_time_total = 0.0
        self.raw_feasible_count = 0
        self.repair_applied_count = 0
        self.failure_count = 0
        self.final_stress_values: list[float] = []
        self.initial_stress_values: list[float] = []
        self.mds_kinds: list[str] = []
        self.failure_messages: list[str] = []
        self.l2r_init_time_s: float | None = None
        self.last_pipeline_result = None
        super().__init__(
            num_nodes,
            demands,
            capacity,
            num_vehicle,
            l2r_path=l2r_path,
            checkpoint_path=checkpoint_path,
            device=device,
        )

    def _get_solver(self):
        if self._solver is None:
            start = time.perf_counter()
            solver = super()._get_solver()
            for module_name in ("upper_model", "lower_model"):
                module = getattr(solver, module_name, None)
                if module is not None:
                    for parameter in module.parameters():
                        parameter.requires_grad_(False)
            self.l2r_init_time_s = time.perf_counter() - start
            return solver
        return self._solver

    def solve(self) -> tuple[np.ndarray, float]:
        if self.c is None:
            raise ValueError("Call setObj first")
        cost_vector = np.asarray(self.c, dtype=np.float64)
        start = time.perf_counter()
        try:
            result = solve_cvrp_from_model(
                self,
                cost_vector,
                max_iter=self._geometry.stress_max_iter,
                tolerance=self._geometry.stress_ftol,
                skip_tolerance=self._geometry.stress_skip_tolerance,
                validation_tolerance=self._geometry.edm_tolerance,
                repair_infeasible_routes=self._repair,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - start
            self.solve_count += 1
            self.solve_time_total += elapsed
            self.failure_count += 1
            self.failure_messages.append(f"{type(exc).__name__}: {exc}")
            raise
        elapsed = time.perf_counter() - start
        self.solve_count += 1
        self.solve_time_total += elapsed
        self.raw_feasible_count += int(not bool(result.repair_applied))
        self.repair_applied_count += int(bool(result.repair_applied))
        self.final_stress_values.append(float(result.final_stress))
        self.initial_stress_values.append(float(result.initial_stress))
        self.mds_kinds.append(str(result.mds_kind))
        self.last_pipeline_result = result
        solution = np.asarray(result.decision_vector, dtype=np.float64)
        return solution, float(result.objective)


# ---------------------------------------------------------------------------
# Predictor, labels, and statistics helpers
# ---------------------------------------------------------------------------


class LinearPredictor(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def make_base_predictor_state(cfg: dict[str, Any], num_edges: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(int(cfg["seed"]))
    predictor = LinearPredictor(
        int(cfg["data"]["num_features"]),
        num_edges,
        bias=bool(cfg["predictor"]["bias"]),
    ).to(dtype=torch.float64)
    return {key: value.detach().cpu().clone() for key, value in predictor.state_dict().items()}


def make_predictor(base_state: dict[str, torch.Tensor], cfg: dict[str, Any], num_edges: int) -> LinearPredictor:
    predictor = LinearPredictor(
        int(cfg["data"]["num_features"]),
        num_edges,
        bias=bool(cfg["predictor"]["bias"]),
    ).to(dtype=torch.float64)
    predictor.load_state_dict(base_state)
    return predictor


def predictor_snapshot(predictor: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in predictor.state_dict().items()}


def state_difference(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> tuple[bool, float, float]:
    if set(before) != set(after):
        return False, INF, INF
    max_diff = 0.0
    l2_diff_sq = 0.0
    for key in before:
        diff = (before[key].to(torch.float64) - after[key].to(torch.float64)).abs()
        if diff.numel():
            max_diff = max(max_diff, float(diff.max().item()))
        l2_diff_sq += float(torch.sum(diff * diff).item())
    return max_diff > 0.0, max_diff, math.sqrt(l2_diff_sq)


def snapshot_l2r_state(solver: Any) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for module_name in ("upper_model", "lower_model"):
        module = getattr(solver, module_name, None)
        if module is None:
            continue
        for name, value in module.state_dict().items():
            state[f"{module_name}.{name}"] = value.detach().cpu().clone()
    return state


def l2r_state_difference(before: dict[str, torch.Tensor], after: dict[str, torch.Tensor]) -> tuple[bool, float]:
    if set(before) != set(after):
        return False, INF
    max_diff = 0.0
    for key in before:
        diff = (before[key].to(torch.float64) - after[key].to(torch.float64)).abs()
        if diff.numel():
            max_diff = max(max_diff, float(diff.max().item()))
    return max_diff <= 0.0, max_diff


def l2r_stats(model: GeometryCVRPModel | None) -> dict[str, Any]:
    if model is None:
        return {}
    attempts = int(model.solve_count)
    failures = int(model.failure_count)
    successes = attempts - failures
    stats: dict[str, Any] = {
        "solve_attempts": attempts,
        "solve_failures": failures,
        "solve_time_s": float(model.solve_time_total),
        "mean_solve_ms": (1000.0 * model.solve_time_total / attempts) if attempts else "",
        "raw_feasible_rate": (model.raw_feasible_count / attempts) if attempts else "",
        "repaired_feasible_rate": (successes / attempts) if attempts else "",
        "repair_applied_count": int(model.repair_applied_count),
        "raw_feasible_count": int(model.raw_feasible_count),
    }
    if model.final_stress_values:
        stats["stress_mean"] = float(np.mean(model.final_stress_values))
        stats["stress_max"] = float(np.max(model.final_stress_values))
        stats["initial_stress_mean"] = float(np.mean(model.initial_stress_values))
    else:
        stats["stress_mean"] = ""
        stats["stress_max"] = ""
        stats["initial_stress_mean"] = ""
    stats["mds_kind_counts"] = json.dumps(dict(sorted(Counter(model.mds_kinds).items())), sort_keys=True)
    return stats


def build_solver(kind: str, cfg: dict[str, Any], dataset: dict[str, Any], geometry: GeometryConfig):
    if kind == "none":
        return None
    if kind == "exact":
        return ExactCVRPModel(
            int(dataset["num_nodes"]),
            dataset["demands"],
            float(dataset["capacity"]),
            int(dataset["num_vehicle"]),
        )
    if kind == "l2r":
        l2r_cfg = cfg["l2r"]
        return GeometryCVRPModel(
            int(dataset["num_nodes"]),
            dataset["demands"],
            float(dataset["capacity"]),
            int(dataset["num_vehicle"]),
            geometry=geometry,
            repair=bool(l2r_cfg["repair_infeasible_routes"]),
            device=str(l2r_cfg["device"]),
            l2r_path=l2r_cfg.get("l2r_path"),
            checkpoint_path=l2r_cfg.get("checkpoint_path"),
        )
    raise ValueError(f"unknown solver: {kind}")


def compute_exact_labels(dataset: dict[str, Any]) -> dict[str, Any]:
    num_nodes = int(dataset["num_nodes"])
    demands = np.asarray(dataset["demands"], dtype=np.float64)
    capacity = float(dataset["capacity"])
    num_vehicle = int(dataset["num_vehicle"])
    costs = np.asarray(dataset["costs"], dtype=np.float64)
    model = ExactCVRPModel(num_nodes, demands, capacity, num_vehicle)
    num_data = costs.shape[0]
    num_edges = len(dataset["edges"])
    weights = np.zeros((num_data, num_edges), dtype=np.float64)
    objectives = np.zeros(num_data, dtype=np.float64)
    routes: list[list[list[int]]] = []
    for index in range(num_data):
        model.setObj(costs[index])
        w, z = model.solve()
        weights[index] = w
        objectives[index] = z
        routes.append(model.last_routes if model.last_routes is not None else [])
    return {
        "w": weights,
        "z": objectives,
        "routes": routes,
        "solve_count": model.solve_count,
        "solve_time_s": float(model.solve_time_total),
    }


def brute_force_small_cvrp(cost_matrix: np.ndarray, demands: Sequence[float], capacity: float, num_vehicle: int) -> float:
    """Independent brute-force optimum for the tiny solver self-check."""
    cost = np.asarray(cost_matrix, dtype=np.float64)
    n = cost.shape[0] - 1
    demand = np.asarray(demands, dtype=np.float64)
    best = INF

    def route_best(nodes: tuple[int, ...]) -> float:
        if len(nodes) < 2 or sum(demand[node - 1] for node in nodes) > capacity + 1e-9:
            return INF
        best_value = INF
        for order in permutations(nodes):
            total = cost[0, order[0]] + cost[order[-1], 0]
            total += sum(cost[order[i], order[i + 1]] for i in range(len(order) - 1))
            best_value = min(best_value, float(total))
        return best_value

    def rec(next_customer: int, routes: list[list[int]]) -> None:
        nonlocal best
        if next_customer > n:
            total = 0.0
            for route in routes:
                value = route_best(tuple(route))
                if not math.isfinite(value):
                    return
                total += value
            best = min(best, total)
            return
        for route in routes:
            route.append(next_customer)
            rec(next_customer + 1, routes)
            route.pop()
        if len(routes) < num_vehicle:
            routes.append([next_customer])
            rec(next_customer + 1, routes)
            routes.pop()

    rec(1, [])
    return float(best)


def self_check_exact_solver() -> None:
    rng = np.random.default_rng(123)
    n = 4
    coords = rng.uniform(0.0, 1.0, size=(n + 1, 2))
    cost = pairwise_distances(coords)
    demands = np.array([1.0, 1.0, 1.0, 1.0])
    capacity = 3.0
    num_vehicle = 2
    _, _, value = exact_cvrp_solution(cost, demands, capacity, num_vehicle, edge_list(n + 1))
    brute = brute_force_small_cvrp(cost, demands, capacity, num_vehicle)
    if not math.isclose(value, brute, rel_tol=1e-9, abs_tol=1e-9):
        raise RuntimeError(f"exact CVRP self-check mismatch: {value} vs {brute}")


def build_batch_plan(n: int, batch_size: int, epochs: int, seed: int) -> list[list[list[int]]]:
    rng = np.random.default_rng(int(seed) + 1000)
    plan: list[list[list[int]]] = []
    for _ in range(epochs):
        permutation = rng.permutation(n)
        batches = [
            [int(index) for index in permutation[start : start + batch_size]]
            for start in range(0, n, batch_size)
        ]
        plan.append(batches)
    return plan


def torch_batch(dataset: dict[str, Any], labels: dict[str, Any], loss_kind: str, indices: Sequence[int]):
    x = torch.tensor(dataset["features"][indices], dtype=torch.float64)
    c = torch.tensor(dataset["costs"][indices], dtype=torch.float64)
    if loss_kind == "mse":
        return x, c, None, None
    w = torch.tensor(labels["w"][indices], dtype=torch.float64)
    z = torch.tensor(labels["z"][indices], dtype=torch.float64)
    return x, c, w, z


def mse_on_split(predictor: nn.Module, dataset: dict[str, Any], split: str) -> float:
    indices = dataset["splits"][split]
    x = torch.tensor(dataset["features"][indices], dtype=torch.float64)
    c = torch.tensor(dataset["costs"][indices], dtype=torch.float64)
    with torch.no_grad():
        prediction = predictor(x)
        value = F.mse_loss(prediction, c)
    return float(value.item())


def make_optimizer(predictor: nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    training = cfg["training"]
    return torch.optim.Adam(
        predictor.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training.get("weight_decay", 0.0)),
    )


def make_spo(cfg: dict[str, Any], solver: Any | None) -> SPOPlus | None:
    if solver is None:
        return None
    return SPOPlus(
        solver,
        processes=int(cfg["l2r"]["processes"]),
        solve_ratio=float(cfg["l2r"]["solve_ratio"]),
        reduction="mean",
    )


def record_failure(failure_rows: list[dict[str, Any]], **values: Any) -> None:
    failure_rows.append(values)


def csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, float):
        return "" if not math.isfinite(value) else value
    return value


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: csv_value(row.get(field, "")) for field in fieldnames})


# ---------------------------------------------------------------------------
# Preflight (one batch, forward -> loss -> backward -> update)
# ---------------------------------------------------------------------------


def run_preflight(
    cfg: dict[str, Any],
    dataset: dict[str, Any],
    labels: dict[str, Any],
    batch_plan: list[list[list[int]]],
    base_state: dict[str, torch.Tensor],
    geometry: GeometryConfig,
    num_edges: int,
    failure_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    first_batch = batch_plan[0][0]
    rows: list[dict[str, Any]] = []
    for exp in cfg["experiments"]:
        row: dict[str, Any] = {
            "experiment_id": exp["id"],
            "loss": exp["loss"],
            "solver": exp["solver"],
            "status": "failed",
            "batch_size": len(first_batch),
            "batch_indices": json.dumps(first_batch),
        }
        predictor = make_predictor(base_state, cfg, num_edges)
        before = predictor_snapshot(predictor)
        optimizer = make_optimizer(predictor, cfg)
        solver = None
        l2r_before: dict[str, torch.Tensor] | None = None
        try:
            solver = build_solver(exp["solver"], cfg, dataset, geometry)
            if exp["solver"] == "l2r":
                assert isinstance(solver, GeometryCVRPModel)
                solver._get_solver()
                l2r_before = snapshot_l2r_state(solver._solver)
            spo = make_spo(cfg, solver) if exp["loss"] == "spo_plus" else None
            xb, cb, wb, zb = torch_batch(dataset, labels, exp["loss"], first_batch)
            start = time.perf_counter()
            prediction = predictor(xb)
            if exp["loss"] == "mse":
                loss = F.mse_loss(prediction, cb)
            else:
                assert spo is not None
                loss = spo(prediction, cb, wb, zb)
            optimizer.zero_grad()
            loss.backward()
            grad_norm = float(
                math.sqrt(
                    sum(
                        float(parameter.grad.detach().pow(2).sum().item())
                        for parameter in predictor.parameters()
                        if parameter.grad is not None
                    )
                )
            )
            optimizer.step()
            elapsed = time.perf_counter() - start
            after = predictor_snapshot(predictor)
            changed, max_diff, l2_diff = state_difference(before, after)
            row.update(
                {
                    "status": "ok",
                    "loss_value": float(loss.item()),
                    "loss_finite": bool(torch.isfinite(loss).item()),
                    "grad_norm": grad_norm,
                    "predictor_param_changed": changed,
                    "predictor_param_max_abs_diff": max_diff,
                    "predictor_param_l2_diff": l2_diff,
                    "elapsed_s": elapsed,
                }
            )
            if l2r_before is not None:
                assert solver is not None and isinstance(solver, GeometryCVRPModel)
                after_l2r = snapshot_l2r_state(solver._solver)
                unchanged, l2r_diff = l2r_state_difference(l2r_before, after_l2r)
                row["l2r_weights_unchanged"] = unchanged
                row["l2r_weights_max_abs_diff"] = l2r_diff
            if solver is not None:
                if isinstance(solver, GeometryCVRPModel):
                    stats = l2r_stats(solver)
                    row.update(
                        {
                            "l2r_solve_attempts": stats["solve_attempts"],
                            "l2r_solve_failures": stats["solve_failures"],
                            "l2r_raw_feasible_rate": stats["raw_feasible_rate"],
                            "l2r_repaired_feasible_rate": stats["repaired_feasible_rate"],
                            "l2r_mean_solve_ms": stats["mean_solve_ms"],
                            "l2r_stress_mean": stats["stress_mean"],
                        }
                    )
                else:
                    row["l2r_solve_attempts"] = 0
                    row["l2r_solve_failures"] = 0
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["elapsed_s"] = row.get("elapsed_s", "")
            record_failure(
                failure_rows,
                experiment_id=exp["id"],
                phase="preflight",
                epoch="",
                batch_index=0,
                batch_indices=json.dumps(first_batch),
                instance_index="",
                solve_call_index=getattr(solver, "solve_count", ""),
                error_type=type(exc).__name__,
                error_message=str(exc),
                elapsed_s=row.get("elapsed_s", ""),
            )
            if l2r_before is not None and solver is not None and exp["solver"] == "l2r":
                try:
                    after_l2r = snapshot_l2r_state(solver._solver)
                    unchanged, l2r_diff = l2r_state_difference(l2r_before, after_l2r)
                    row["l2r_weights_unchanged"] = unchanged
                    row["l2r_weights_max_abs_diff"] = l2r_diff
                except Exception:
                    pass
            if solver is not None and isinstance(solver, GeometryCVRPModel):
                stats = l2r_stats(solver)
                row["l2r_solve_attempts"] = stats["solve_attempts"]
                row["l2r_solve_failures"] = stats["solve_failures"]
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate_local(
    geometry: GeometryConfig,
    cfg: dict[str, Any],
    dataset: dict[str, Any],
    labels: dict[str, Any],
    failure_rows: list[dict[str, Any]],
    experiment_id: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate the true test costs with the exact and geometry-adapted solvers."""
    test_indices = dataset["splits"]["test"]
    c_test = np.asarray(dataset["costs"][test_indices], dtype=np.float64)
    z_opt = np.asarray(labels["z"][test_indices], dtype=np.float64)
    num_nodes = int(dataset["num_nodes"])
    demands = np.asarray(dataset["demands"], dtype=np.float64)
    capacity = float(dataset["capacity"])
    num_vehicle = int(dataset["num_vehicle"])

    exact = ExactCVRPModel(num_nodes, demands, capacity, num_vehicle)
    exact_true_cost = []
    exact_regrets = []
    for local_index, instance_index in enumerate(test_indices.tolist()):
        exact.setObj(c_test[local_index])
        try:
            w, z = exact.solve()
        except Exception as exc:
            record_failure(
                failure_rows,
                experiment_id=experiment_id,
                phase="eval_exact_true",
                epoch="",
                batch_index="",
                batch_indices="",
                instance_index=int(instance_index),
                solve_call_index=exact.solve_count,
                error_type=type(exc).__name__,
                error_message=str(exc),
                elapsed_s="",
            )
            continue
        true_cost = float(c_test[local_index] @ w)
        exact_true_cost.append(true_cost)
        if abs(float(z_opt[local_index])) > 1e-12:
            exact_regrets.append(100.0 * (true_cost - float(z_opt[local_index])) / abs(float(z_opt[local_index])))
    exact_metrics = {
        "exact_true_solve_attempts": exact.solve_count,
        "exact_true_mean_solve_ms": (1000.0 * exact.solve_time_total / exact.solve_count) if exact.solve_count else "",
        "exact_true_true_optimum_mean": float(np.mean(z_opt)),
        "exact_true_decision_cost_mean": float(np.mean(exact_true_cost)) if exact_true_cost else "",
        "exact_true_regret_percent": float(np.mean(exact_regrets)) if exact_regrets else "",
    }

    l2r = GeometryCVRPModel(
        num_nodes,
        demands,
        capacity,
        num_vehicle,
        geometry=geometry,
        repair=bool(cfg["l2r"]["repair_infeasible_routes"]),
        device=str(cfg["l2r"]["device"]),
        l2r_path=cfg["l2r"].get("l2r_path"),
        checkpoint_path=cfg["l2r"].get("checkpoint_path"),
    )
    l2r._get_solver()
    l2r_true_cost = []
    l2r_regrets = []
    for local_index, instance_index in enumerate(test_indices.tolist()):
        l2r.setObj(c_test[local_index])
        try:
            w, z = l2r.solve()
        except Exception as exc:
            record_failure(
                failure_rows,
                experiment_id=experiment_id,
                phase="eval_l2r_true",
                epoch="",
                batch_index="",
                batch_indices="",
                instance_index=int(instance_index),
                solve_call_index=l2r.solve_count,
                error_type=type(exc).__name__,
                error_message=str(exc),
                elapsed_s="",
            )
            continue
        true_cost = float(c_test[local_index] @ w)
        l2r_true_cost.append(true_cost)
        if abs(float(z_opt[local_index])) > 1e-12:
            l2r_regrets.append(100.0 * (true_cost - float(z_opt[local_index])) / abs(float(z_opt[local_index])))
    l2r_true_metrics = {
        "l2r_true_solve_attempts": l2r.solve_count,
        "l2r_true_solve_failures": l2r.failure_count,
        "l2r_true_mean_solve_ms": (1000.0 * l2r.solve_time_total / l2r.solve_count) if l2r.solve_count else "",
        "l2r_true_raw_feasible_rate": (l2r.raw_feasible_count / l2r.solve_count) if l2r.solve_count else "",
        "l2r_true_repaired_feasible_rate": ((l2r.solve_count - l2r.failure_count) / l2r.solve_count) if l2r.solve_count else "",
        "l2r_true_decision_cost_mean": float(np.mean(l2r_true_cost)) if l2r_true_cost else "",
        "l2r_true_regret_percent": float(np.mean(l2r_regrets)) if l2r_regrets else "",
        "l2r_true_stress_mean": float(np.mean(l2r.final_stress_values)) if l2r.final_stress_values else "",
    }
    return {**exact_metrics, **l2r_true_metrics}, []


def run_l2r_predicted_eval(
    predictor: nn.Module,
    cfg: dict[str, Any],
    dataset: dict[str, Any],
    labels: dict[str, Any],
    geometry: GeometryConfig,
    failure_rows: list[dict[str, Any]],
    experiment_id: str,
    num_edges: int,
) -> dict[str, Any]:
    test_indices = dataset["splits"]["test"]
    x_test = torch.tensor(dataset["features"][test_indices], dtype=torch.float64)
    c_test = np.asarray(dataset["costs"][test_indices], dtype=np.float64)
    z_opt = np.asarray(labels["z"][test_indices], dtype=np.float64)
    with torch.no_grad():
        pred_test = predictor(x_test).detach().cpu().numpy().astype(np.float64)

    # Exact evaluation of the predicted costs.
    exact = ExactCVRPModel(
        int(dataset["num_nodes"]),
        np.asarray(dataset["demands"], dtype=np.float64),
        float(dataset["capacity"]),
        int(dataset["num_vehicle"]),
    )
    exact_costs = []
    exact_regrets = []
    for local_index, instance_index in enumerate(test_indices.tolist()):
        exact.setObj(pred_test[local_index])
        try:
            w, z = exact.solve()
        except Exception as exc:
            record_failure(
                failure_rows,
                experiment_id=experiment_id,
                phase="eval_exact_pred",
                epoch="",
                batch_index="",
                batch_indices="",
                instance_index=int(instance_index),
                solve_call_index=exact.solve_count,
                error_type=type(exc).__name__,
                error_message=str(exc),
                elapsed_s="",
            )
            continue
        true_cost = float(c_test[local_index] @ w)
        exact_costs.append(true_cost)
        if abs(float(z_opt[local_index])) > 1e-12:
            exact_regrets.append(100.0 * (true_cost - float(z_opt[local_index])) / abs(float(z_opt[local_index])))

    # L2R evaluation of the predicted costs.  Failures are recorded, never skipped.
    l2r = GeometryCVRPModel(
        int(dataset["num_nodes"]),
        np.asarray(dataset["demands"], dtype=np.float64),
        float(dataset["capacity"]),
        int(dataset["num_vehicle"]),
        geometry=geometry,
        repair=bool(cfg["l2r"]["repair_infeasible_routes"]),
        device=str(cfg["l2r"]["device"]),
        l2r_path=cfg["l2r"].get("l2r_path"),
        checkpoint_path=cfg["l2r"].get("checkpoint_path"),
    )
    l2r._get_solver()
    l2r_costs = []
    l2r_regrets = []
    for local_index, instance_index in enumerate(test_indices.tolist()):
        l2r.setObj(pred_test[local_index])
        try:
            w, z = l2r.solve()
        except Exception as exc:
            record_failure(
                failure_rows,
                experiment_id=experiment_id,
                phase="eval_l2r_pred",
                epoch="",
                batch_index="",
                batch_indices="",
                instance_index=int(instance_index),
                solve_call_index=l2r.solve_count,
                error_type=type(exc).__name__,
                error_message=str(exc),
                elapsed_s="",
            )
            continue
        true_cost = float(c_test[local_index] @ w)
        l2r_costs.append(true_cost)
        if abs(float(z_opt[local_index])) > 1e-12:
            l2r_regrets.append(100.0 * (true_cost - float(z_opt[local_index])) / abs(float(z_opt[local_index])))
    l2r_stats_values = l2r_stats(l2r)
    return {
        "test_mse": float(np.mean((pred_test - c_test) ** 2)),
        "test_true_optimal_mean": float(np.mean(z_opt)),
        "test_exact_solve_count": exact.solve_count,
        "test_exact_solve_time_s": float(exact.solve_time_total),
        "test_exact_mean_solve_ms": (1000.0 * exact.solve_time_total / exact.solve_count) if exact.solve_count else "",
        "test_exact_decision_cost_mean": float(np.mean(exact_costs)) if exact_costs else "",
        "test_regret_exact_percent": float(np.mean(exact_regrets)) if exact_regrets else "",
        "test_l2r_solve_attempts": l2r_stats_values["solve_attempts"],
        "test_l2r_solve_failures": l2r_stats_values["solve_failures"],
        "test_l2r_solve_time_s": l2r_stats_values["solve_time_s"],
        "test_l2r_mean_solve_ms": l2r_stats_values["mean_solve_ms"],
        "test_l2r_raw_feasible_rate": l2r_stats_values["raw_feasible_rate"],
        "test_l2r_repaired_feasible_rate": l2r_stats_values["repaired_feasible_rate"],
        "test_l2r_stress_mean": l2r_stats_values["stress_mean"],
        "test_l2r_stress_max": l2r_stats_values["stress_max"],
        "test_l2r_mds_kind_counts": l2r_stats_values["mds_kind_counts"],
        "test_l2r_decision_cost_mean": float(np.mean(l2r_costs)) if l2r_costs else "",
        "test_regret_l2r_percent": float(np.mean(l2r_regrets)) if l2r_regrets else "",
    }


def run_oracle_gap(
    predictor: nn.Module,
    cfg: dict[str, Any],
    dataset: dict[str, Any],
    labels: dict[str, Any],
    geometry: GeometryConfig,
    failure_rows: list[dict[str, Any]],
    experiment_id: str,
    num_edges: int,
) -> list[dict[str, Any]]:
    """Compare exact and L2R on the same small set of SPO+ perturbed costs."""
    test_indices = dataset["splits"]["test"]
    x_test = torch.tensor(dataset["features"][test_indices], dtype=torch.float64)
    c_test = np.asarray(dataset["costs"][test_indices], dtype=np.float64)
    with torch.no_grad():
        pred_test = predictor(x_test).detach().cpu().numpy().astype(np.float64)
    count = min(int(cfg["evaluation"]["oracle_gap_samples"]), len(test_indices))
    exact = ExactCVRPModel(
        int(dataset["num_nodes"]),
        np.asarray(dataset["demands"], dtype=np.float64),
        float(dataset["capacity"]),
        int(dataset["num_vehicle"]),
    )
    l2r = GeometryCVRPModel(
        int(dataset["num_nodes"]),
        np.asarray(dataset["demands"], dtype=np.float64),
        float(dataset["capacity"]),
        int(dataset["num_vehicle"]),
        geometry=geometry,
        repair=bool(cfg["l2r"]["repair_infeasible_routes"]),
        device=str(cfg["l2r"]["device"]),
        l2r_path=cfg["l2r"].get("l2r_path"),
        checkpoint_path=cfg["l2r"].get("checkpoint_path"),
    )
    l2r._get_solver()
    rows: list[dict[str, Any]] = []
    for sample_index in range(count):
        instance_index = int(test_indices[sample_index])
        perturbed = 2.0 * pred_test[sample_index] - c_test[sample_index]
        row: dict[str, Any] = {
            "experiment_id": experiment_id,
            "sample_index": sample_index,
            "test_index": instance_index,
            "perturbation": "2*predicted_cost - true_cost",
            "status": "failed",
        }
        exact_start = time.perf_counter()
        try:
            exact.setObj(perturbed)
            w_exact, z_exact = exact.solve()
        except Exception as exc:
            elapsed = time.perf_counter() - exact_start
            row["error"] = f"{type(exc).__name__}: {exc}"
            record_failure(
                failure_rows,
                experiment_id=experiment_id,
                phase="oracle_gap_exact",
                epoch="",
                batch_index="",
                batch_indices="",
                instance_index=instance_index,
                solve_call_index=exact.solve_count,
                error_type=type(exc).__name__,
                error_message=str(exc),
                elapsed_s=elapsed,
            )
            rows.append(row)
            continue
        exact_time = time.perf_counter() - exact_start
        true_exact = float(c_test[sample_index] @ w_exact)
        row.update(
            {
                "exact_perturbed_objective": float(perturbed @ w_exact),
                "exact_true_cost_objective": true_exact,
                "exact_solve_time_s": exact_time,
            }
        )
        l2r_start = time.perf_counter()
        try:
            l2r.setObj(perturbed)
            w_l2r, z_l2r = l2r.solve()
        except Exception as exc:
            elapsed = time.perf_counter() - l2r_start
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["l2r_solve_time_s"] = elapsed
            record_failure(
                failure_rows,
                experiment_id=experiment_id,
                phase="oracle_gap_l2r",
                epoch="",
                batch_index="",
                batch_indices="",
                instance_index=instance_index,
                solve_call_index=l2r.solve_count,
                error_type=type(exc).__name__,
                error_message=str(exc),
                elapsed_s=elapsed,
            )
            rows.append(row)
            continue
        l2r_time = time.perf_counter() - l2r_start
        exact_value = float(perturbed @ w_exact)
        l2r_value = float(perturbed @ w_l2r)
        row.update(
            {
                "status": "ok",
                "l2r_perturbed_objective": l2r_value,
                "l2r_true_cost_objective": float(c_test[sample_index] @ w_l2r),
                "oracle_gap_percent": 100.0 * (l2r_value - exact_value) / max(abs(exact_value), 1e-9),
                "l2r_solve_time_s": l2r_time,
                "l2r_raw_feasible": not bool(l2r.last_pipeline_result.repair_applied),
                "l2r_repair_applied": bool(l2r.last_pipeline_result.repair_applied),
                "l2r_stress": float(l2r.last_pipeline_result.final_stress),
            }
        )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def run_experiment(
    exp: dict[str, Any],
    cfg: dict[str, Any],
    dataset: dict[str, Any],
    labels: dict[str, Any],
    batch_plan: list[list[list[int]]],
    base_state: dict[str, torch.Tensor],
    geometry: GeometryConfig,
    num_edges: int,
    failure_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    training = cfg["training"]
    exp_id = str(exp["id"])
    loss_kind = str(exp["loss"])
    solver_kind = str(exp["solver"])
    failure_start = len(failure_rows)
    result: dict[str, Any] = {
        "experiment_id": exp_id,
        "loss": loss_kind,
        "solver": solver_kind,
        "status": "failed",
        "error": "",
        "seed": int(cfg["seed"]),
        "num_nodes": int(cfg["data"]["num_nodes"]),
        "num_customers": int(cfg["data"]["num_customers"]),
        "num_features": int(cfg["data"]["num_features"]),
        "num_edges": num_edges,
        "train_size": int(cfg["data"]["train_size"]),
        "val_size": int(cfg["data"]["val_size"]),
        "test_size": int(cfg["data"]["test_size"]),
        "capacity": float(cfg["data"]["capacity"]),
        "num_vehicle": int(cfg["data"]["num_vehicle"]),
        "demands": json.dumps([float(v) for v in cfg["data"]["demands"]]),
        "epochs": int(training["epochs"]),
        "batch_size": int(training["batch_size"]),
        "learning_rate": float(training["learning_rate"]),
        "optimizer": str(training["optimizer"]),
        "weight_decay": float(training.get("weight_decay", 0.0)),
        "geometry_edm_tolerance": geometry.edm_tolerance,
        "geometry_stress_max_iter": geometry.stress_max_iter,
        "geometry_stress_ftol": geometry.stress_ftol,
        "geometry_stress_skip_tolerance": geometry.stress_skip_tolerance,
        "l2r_device": str(cfg["l2r"]["device"]),
        "l2r_processes": int(cfg["l2r"]["processes"]),
        "l2r_solve_ratio": float(cfg["l2r"]["solve_ratio"]),
        "l2r_repair_infeasible_routes": bool(cfg["l2r"]["repair_infeasible_routes"]),
    }
    experiment_start = time.perf_counter()
    predictor = make_predictor(base_state, cfg, num_edges)
    predictor_before = predictor_snapshot(predictor)
    optimizer = make_optimizer(predictor, cfg)
    solver = None
    spo = None
    l2r_before: dict[str, torch.Tensor] | None = None
    l2r_trainable = ""
    epoch_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    training_succeeded = False
    training_time = 0.0

    try:
        solver = build_solver(solver_kind, cfg, dataset, geometry)
        if solver_kind == "l2r":
            assert isinstance(solver, GeometryCVRPModel)
            solver._get_solver()
            l2r_trainable = int(
                sum(
                    parameter.numel()
                    for module_name in ("upper_model", "lower_model")
                    for parameter in getattr(solver._solver, module_name).parameters()
                    if parameter.requires_grad
                )
            )
            l2r_before = snapshot_l2r_state(solver._solver)
        elif solver_kind == "exact":
            assert isinstance(solver, ExactCVRPModel)
            l2r_trainable = ""
        if loss_kind == "spo_plus":
            spo = make_spo(cfg, solver)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        record_failure(
            failure_rows,
            experiment_id=exp_id,
            phase="setup",
            epoch="",
            batch_index="",
            batch_indices="",
            instance_index="",
            solve_call_index="",
            error_type=type(exc).__name__,
            error_message=str(exc),
            elapsed_s="",
        )

    if not result["error"]:
        train_start = time.perf_counter()
        current_epoch = 0
        try:
            for epoch_index, batches in enumerate(batch_plan, start=1):
                current_epoch = epoch_index
                epoch_start = time.perf_counter()
                losses: list[float] = []
                for batch_index, batch in enumerate(batches):
                    try:
                        xb, cb, wb, zb = torch_batch(dataset, labels, loss_kind, batch)
                        prediction = predictor(xb)
                        if loss_kind == "mse":
                            loss = F.mse_loss(prediction, cb)
                        else:
                            assert spo is not None
                            loss = spo(prediction, cb, wb, zb)
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                        losses.append(float(loss.item()))
                    except Exception as exc:
                        record_failure(
                            failure_rows,
                            experiment_id=exp_id,
                            phase="train_batch",
                            epoch=epoch_index,
                            batch_index=batch_index,
                            batch_indices=json.dumps(batch),
                            instance_index="",
                            solve_call_index=getattr(solver, "solve_count", ""),
                            error_type=type(exc).__name__,
                            error_message=str(exc),
                            elapsed_s="",
                        )
                        raise
                mean_loss = float(np.mean(losses)) if losses else ""
                test_mse = mse_on_split(predictor, dataset, "test")
                val_mse = mse_on_split(predictor, dataset, "val")
                epoch_rows.append(
                    {
                        "experiment_id": exp_id,
                        "epoch": epoch_index,
                        "num_batches": len(batches),
                        "mean_train_loss": mean_loss,
                        "test_mse": test_mse,
                        "val_mse": val_mse,
                        "epoch_time_s": time.perf_counter() - epoch_start,
                        "status": "ok",
                        "error": "",
                    }
                )
            training_succeeded = True
        except Exception as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            if not epoch_rows or epoch_rows[-1]["epoch"] != current_epoch:
                epoch_rows.append(
                    {
                        "experiment_id": exp_id,
                        "epoch": current_epoch,
                        "num_batches": "",
                        "mean_train_loss": "",
                        "test_mse": "",
                        "val_mse": "",
                        "epoch_time_s": "",
                        "status": "failed",
                        "error": str(exc),
                    }
                )
            else:
                epoch_rows[-1]["status"] = "failed"
                epoch_rows[-1]["error"] = str(exc)
        training_time = time.perf_counter() - train_start
        result["train_total_time_s"] = training_time

    predictor_after = predictor_snapshot(predictor)
    changed, max_diff, l2_diff = state_difference(predictor_before, predictor_after)
    result.update(
        {
            "predictor_param_count": int(sum(parameter.numel() for parameter in predictor.parameters())),
            "predictor_param_changed": changed,
            "predictor_param_max_abs_diff": max_diff,
            "predictor_param_l2_diff": l2_diff,
        }
    )
    if solver_kind == "l2r" and l2r_before is not None and solver is not None:
        assert isinstance(solver, GeometryCVRPModel)
        after_l2r = snapshot_l2r_state(solver._solver)
        unchanged, l2r_diff = l2r_state_difference(l2r_before, after_l2r)
        result.update(
            {
                "l2r_init_time_s": solver.l2r_init_time_s if solver.l2r_init_time_s is not None else "",
                "l2r_trainable_parameters": l2r_trainable,
                "l2r_weights_unchanged": unchanged,
                "l2r_weights_max_abs_diff": l2r_diff,
            }
        )
    elif solver_kind == "exact":
        result.update(
            {
                "l2r_init_time_s": "",
                "l2r_trainable_parameters": "",
                "l2r_weights_unchanged": "",
                "l2r_weights_max_abs_diff": "",
            }
        )
    else:
        result.update(
            {
                "l2r_init_time_s": "",
                "l2r_trainable_parameters": "",
                "l2r_weights_unchanged": "",
                "l2r_weights_max_abs_diff": "",
            }
        )

    # Training solver statistics.
    if solver_kind == "exact" and isinstance(solver, ExactCVRPModel):
        result.update(
            {
                "train_solve_attempts": solver.solve_count,
                "train_solve_failures": 0,
                "train_solve_time_s": float(solver.solve_time_total),
                "train_mean_solve_ms": (1000.0 * solver.solve_time_total / solver.solve_count) if solver.solve_count else "",
            }
        )
        if epoch_rows:
            result["final_epoch_train_loss"] = epoch_rows[-1]["mean_train_loss"]
            result["final_epoch_test_mse"] = epoch_rows[-1]["test_mse"]
            result["final_val_mse"] = epoch_rows[-1]["val_mse"]
        if training_succeeded:
            try:
                metrics = run_l2r_predicted_eval(
                    predictor, cfg, dataset, labels, geometry, failure_rows, exp_id, num_edges
                )
                result.update(metrics)
                oracle_rows = run_oracle_gap(
                    predictor, cfg, dataset, labels, geometry, failure_rows, exp_id, num_edges
                )
            except Exception as exc:
                result["error"] = f"evaluation failed: {type(exc).__name__}: {exc}"
                record_failure(
                    failure_rows,
                    experiment_id=exp_id,
                    phase="evaluation",
                    epoch="",
                    batch_index="",
                    batch_indices="",
                    instance_index="",
                    solve_call_index="",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    elapsed_s="",
                )
    elif solver_kind == "l2r" and isinstance(solver, GeometryCVRPModel):
        stats = l2r_stats(solver)
        result.update(
            {
                "train_solve_attempts": stats["solve_attempts"],
                "train_solve_failures": stats["solve_failures"],
                "train_solve_time_s": stats["solve_time_s"],
                "train_mean_solve_ms": stats["mean_solve_ms"],
                "train_l2r_raw_feasible_rate": stats["raw_feasible_rate"],
                "train_l2r_repaired_feasible_rate": stats["repaired_feasible_rate"],
                "train_stress_mean": stats["stress_mean"],
                "train_stress_max": stats["stress_max"],
                "train_mds_kind_counts": stats["mds_kind_counts"],
            }
        )
        if epoch_rows:
            result["final_epoch_train_loss"] = epoch_rows[-1]["mean_train_loss"]
            result["final_epoch_test_mse"] = epoch_rows[-1]["test_mse"]
            result["final_val_mse"] = epoch_rows[-1]["val_mse"]
        if training_succeeded:
            try:
                metrics = run_l2r_predicted_eval(
                    predictor, cfg, dataset, labels, geometry, failure_rows, exp_id, num_edges
                )
                result.update(metrics)
                oracle_rows = run_oracle_gap(
                    predictor, cfg, dataset, labels, geometry, failure_rows, exp_id, num_edges
                )
            except Exception as exc:
                result["error"] = f"evaluation failed: {type(exc).__name__}: {exc}"
                record_failure(
                    failure_rows,
                    experiment_id=exp_id,
                    phase="evaluation",
                    epoch="",
                    batch_index="",
                    batch_indices="",
                    instance_index="",
                    solve_call_index="",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    elapsed_s="",
                )
    else:
        # MSE-only group: no training solver, but evaluate with both solvers.
        result.update(
            {
                "train_solve_attempts": "",
                "train_solve_failures": "",
                "train_solve_time_s": "",
                "train_mean_solve_ms": "",
            }
        )
        if epoch_rows:
            result["final_epoch_train_loss"] = epoch_rows[-1]["mean_train_loss"]
            result["final_epoch_test_mse"] = epoch_rows[-1]["test_mse"]
            result["final_val_mse"] = epoch_rows[-1]["val_mse"]
        if training_succeeded:
            try:
                metrics = run_l2r_predicted_eval(
                    predictor, cfg, dataset, labels, geometry, failure_rows, exp_id, num_edges
                )
                result.update(metrics)
                oracle_rows = run_oracle_gap(
                    predictor, cfg, dataset, labels, geometry, failure_rows, exp_id, num_edges
                )
            except Exception as exc:
                result["error"] = f"evaluation failed: {type(exc).__name__}: {exc}"
                record_failure(
                    failure_rows,
                    experiment_id=exp_id,
                    phase="evaluation",
                    epoch="",
                    batch_index="",
                    batch_indices="",
                    instance_index="",
                    solve_call_index="",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    elapsed_s="",
                )

    new_failures = len(failure_rows) - failure_start
    if training_succeeded and not result["error"]:
        result["status"] = "partial" if new_failures else "ok"
    else:
        result["status"] = "failed"
    if epoch_rows:
        result["final_test_mse"] = epoch_rows[-1].get("test_mse", "")
        result["test_mse"] = result.get("test_mse", epoch_rows[-1].get("test_mse", ""))
    if oracle_rows:
        gaps = [row["oracle_gap_percent"] for row in oracle_rows if row.get("status") == "ok"]
        result["oracle_gap_mean_percent"] = float(np.mean(gaps)) if gaps else ""
        result["oracle_gap_max_percent"] = float(np.max(gaps)) if gaps else ""
        result["oracle_gap_samples"] = len(oracle_rows)
    else:
        result["oracle_gap_mean_percent"] = ""
        result["oracle_gap_max_percent"] = ""
        result["oracle_gap_samples"] = ""
    result["experiment_total_time_s"] = time.perf_counter() - experiment_start
    return result, epoch_rows, oracle_rows


# ---------------------------------------------------------------------------
# CSV schemas
# ---------------------------------------------------------------------------

RESULT_FIELDS = [
    "experiment_id", "loss", "solver", "status", "error",
    "seed", "num_nodes", "num_customers", "num_features", "num_edges",
    "train_size", "val_size", "test_size", "capacity", "num_vehicle", "demands",
    "epochs", "batch_size", "learning_rate", "optimizer", "weight_decay",
    "geometry_edm_tolerance", "geometry_stress_max_iter", "geometry_stress_ftol", "geometry_stress_skip_tolerance",
    "l2r_device", "l2r_processes", "l2r_solve_ratio", "l2r_repair_infeasible_routes",
    "final_epoch_train_loss", "final_val_mse", "final_test_mse", "test_mse",
    "test_true_optimal_mean", "test_exact_solve_count", "test_exact_solve_time_s", "test_exact_mean_solve_ms",
    "test_exact_decision_cost_mean", "test_regret_exact_percent",
    "test_l2r_solve_attempts", "test_l2r_solve_failures", "test_l2r_solve_time_s", "test_l2r_mean_solve_ms",
    "test_l2r_raw_feasible_rate", "test_l2r_repaired_feasible_rate",
    "test_l2r_stress_mean", "test_l2r_stress_max", "test_l2r_mds_kind_counts",
    "test_l2r_decision_cost_mean", "test_regret_l2r_percent",
    "train_total_time_s", "train_solve_attempts", "train_solve_failures", "train_solve_time_s", "train_mean_solve_ms",
    "train_l2r_raw_feasible_rate", "train_l2r_repaired_feasible_rate",
    "train_stress_mean", "train_stress_max", "train_mds_kind_counts",
    "l2r_init_time_s", "l2r_trainable_parameters", "l2r_weights_unchanged", "l2r_weights_max_abs_diff",
    "predictor_param_count", "predictor_param_changed", "predictor_param_max_abs_diff", "predictor_param_l2_diff",
    "oracle_gap_mean_percent", "oracle_gap_max_percent", "oracle_gap_samples", "experiment_total_time_s",
]

EPOCH_FIELDS = [
    "experiment_id", "epoch", "num_batches", "mean_train_loss",
    "test_mse", "val_mse", "epoch_time_s", "status", "error",
]

PREFLIGHT_FIELDS = [
    "experiment_id", "loss", "solver", "status", "error", "batch_size", "batch_indices",
    "loss_value", "loss_finite", "grad_norm",
    "predictor_param_changed", "predictor_param_max_abs_diff", "predictor_param_l2_diff",
    "l2r_weights_unchanged", "l2r_weights_max_abs_diff",
    "l2r_solve_attempts", "l2r_solve_failures", "l2r_raw_feasible_rate",
    "l2r_repaired_feasible_rate", "l2r_mean_solve_ms", "l2r_stress_mean", "elapsed_s",
]

ORACLE_FIELDS = [
    "experiment_id", "sample_index", "test_index", "perturbation", "status", "error",
    "exact_perturbed_objective", "exact_true_cost_objective", "exact_solve_time_s",
    "l2r_perturbed_objective", "l2r_true_cost_objective", "oracle_gap_percent",
    "l2r_solve_time_s", "l2r_raw_feasible", "l2r_repair_applied", "l2r_stress",
]

FAILURE_FIELDS = [
    "experiment_id", "phase", "epoch", "batch_index", "batch_indices", "instance_index",
    "solve_call_index", "error_type", "error_message", "elapsed_s",
]

BASELINE_FIELDS = [
    "exact_true_solve_attempts", "exact_true_mean_solve_ms", "exact_true_true_optimum_mean",
    "exact_true_decision_cost_mean", "exact_true_regret_percent",
    "l2r_true_solve_attempts", "l2r_true_solve_failures", "l2r_true_mean_solve_ms",
    "l2r_true_raw_feasible_rate", "l2r_true_repaired_feasible_rate",
    "l2r_true_decision_cost_mean", "l2r_true_regret_percent", "l2r_true_stress_mean",
]


# ---------------------------------------------------------------------------
# Program entry point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Small SPO+ CVRP experiment")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    geometry = GeometryConfig.from_config(cfg)
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    self_check_exact_solver()
    dataset = generate_dataset(cfg)
    num_edges = len(dataset["edges"])
    labels = compute_exact_labels(dataset)
    batch_plan = build_batch_plan(
        int(cfg["data"]["train_size"]),
        int(cfg["training"]["batch_size"]),
        int(cfg["training"]["epochs"]),
        int(cfg["seed"]),
    )
    base_state = make_base_predictor_state(cfg, num_edges)
    failure_rows: list[dict[str, Any]] = []

    print("SPO+ small CVRP experiment")
    print(f"  dataset: train/val/test = {len(dataset['splits']['train'])}/{len(dataset['splits']['val'])}/{len(dataset['splits']['test'])}")
    print(f"  nodes={dataset['num_nodes']} edges={num_edges} features={cfg['data']['num_features']} seed={cfg['seed']}")
    print(f"  exact labels time: {labels['solve_time_s']:.3f}s, total exact solves: {labels['solve_count']}")
    test_z = labels["z"][dataset["splits"]["test"]]
    print(f"  test exact true optimum range: [{test_z.min():.6f}, {test_z.max():.6f}]")

    print("\n[preflight] one batch forward -> loss -> backward -> update")
    preflight_rows = run_preflight(
        cfg, dataset, labels, batch_plan, base_state, geometry, num_edges, failure_rows
    )
    write_csv(output_dir / "spo_plus_preflight.csv", preflight_rows, PREFLIGHT_FIELDS)
    for row in preflight_rows:
        print(f"  {row['experiment_id']}: status={row['status']} loss={row.get('loss_value', '')} "
              f"changed={row.get('predictor_param_changed', '')} error={row.get('error', '')}")
    if any(row["status"] != "ok" for row in preflight_rows):
        write_csv(output_dir / "spo_plus_failures.csv", failure_rows, FAILURE_FIELDS)
        print("Preflight failed; full experiments were not started.")
        return 2
    if args.preflight_only:
        write_csv(output_dir / "spo_plus_failures.csv", failure_rows, FAILURE_FIELDS)
        return 0

    print("\n[test solver evaluation] L2R on true test costs (shared baseline)")
    baseline_metrics, _ = evaluate_local(
        geometry, cfg, dataset, labels, failure_rows, "L2R_true_baseline"
    )
    write_csv(output_dir / "spo_plus_l2r_true_baseline.csv", [baseline_metrics], BASELINE_FIELDS)
    print(f"  exact true-cost regret: {baseline_metrics.get('exact_true_regret_percent')}%")
    print(f"  L2R true-cost regret: {baseline_metrics.get('l2r_true_regret_percent')}%")

    results: list[dict[str, Any]] = []
    epoch_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []

    for exp in cfg["experiments"]:
        print(f"\n[experiment] {exp['id']} (loss={exp['loss']}, solver={exp['solver']})")
        result, exp_epochs, exp_oracle = run_experiment(
            exp, cfg, dataset, labels, batch_plan, base_state, geometry, num_edges, failure_rows
        )
        results.append(result)
        epoch_rows.extend(exp_epochs)
        oracle_rows.extend(exp_oracle)
        write_csv(output_dir / "spo_plus_results.csv", results, RESULT_FIELDS)
        write_csv(output_dir / "spo_plus_epoch_losses.csv", epoch_rows, EPOCH_FIELDS)
        write_csv(output_dir / "spo_plus_oracle_gap.csv", oracle_rows, ORACLE_FIELDS)
        write_csv(output_dir / "spo_plus_failures.csv", failure_rows, FAILURE_FIELDS)
        print(
            f"  status={result['status']} test_mse={result.get('test_mse', '')} "
            f"regret_exact={result.get('test_regret_exact_percent', '')}% "
            f"regret_l2r={result.get('test_regret_l2r_percent', '')}% "
            f"error={result.get('error', '')}"
        )

    print("\nWrote:")
    for name in (
        "spo_plus_results.csv",
        "spo_plus_epoch_losses.csv",
        "spo_plus_preflight.csv",
        "spo_plus_oracle_gap.csv",
        "spo_plus_failures.csv",
        "spo_plus_l2r_true_baseline.csv",
    ):
        print(f"  {output_dir / name}")
    return 0 if all(result["status"] == "ok" for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
