"""Observed rollout of the real L2R CVRP solver.

Tracing is off by default at the public :class:`CVRPTracer` level.  When
disabled, ``solve`` calls ``solver.solve`` directly and returns ``trace=None``.
When enabled, the rollout mirrors ``L2RSolver.solve`` exactly, while recording
the official upper-model internals through :class:`UpperTraceSession` and
snapshotting candidate sets around the native environment/model calls.  The
network, search policy, weights and env behaviour are not changed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .cost_diagnostics import (
    CostProxyAlignment,
    diagnose_cost_proxy_alignment,
    proxy_distance_matrix,
)
from .upper_trace import (
    UpperStepTrace,
    UpperTraceSession,
    UpperStaticTrace,
)


def _as_node_tuple(values: torch.Tensor) -> Tuple[int, ...]:
    if values.numel() == 0:
        return ()
    return tuple(int(v) for v in values.detach().to("cpu").reshape(-1).tolist())


def _mask_nodes(mask: torch.Tensor) -> Tuple[int, ...]:
    return _as_node_tuple(torch.nonzero(mask, as_tuple=False).flatten())


@dataclass
class _PreUpperCandidates:
    step_index: int
    selected_count: int
    current_node: int
    all_nodes: Tuple[int, ...]
    hard_feasible_nodes: Tuple[int, ...]
    visited_excluded_nodes: Tuple[int, ...]
    capacity_excluded_nodes: Tuple[int, ...]
    other_hard_excluded_nodes: Tuple[int, ...]
    static_reduction_excluded_nodes: Tuple[int, ...]
    pre_fallback_valid_count: int
    fallback_triggered: bool


@dataclass
class CandidateSpaceRecord:
    """Classification of the candidate set at one upper-scoring decision."""

    step_index: int
    selected_count: int
    current_node: int
    all_nodes: Tuple[int, ...]
    hard_feasible_nodes: Tuple[int, ...]
    visited_excluded_nodes: Tuple[int, ...]
    capacity_excluded_nodes: Tuple[int, ...]
    other_hard_excluded_nodes: Tuple[int, ...]
    static_reduction_excluded_nodes: Tuple[int, ...]
    fallback_triggered: bool
    pre_fallback_valid_count: int
    upper_candidate_nodes: Tuple[int, ...]
    upper_valid_count: int
    upper_candidate_scores: Dict[int, float]
    upper_scores_global: Tuple[float, ...]
    upper_candidate_ranking: Tuple[int, ...]
    env_sorted_nodes: Tuple[int, ...]
    lower_candidate_nodes: Tuple[int, ...]
    lower_padded_indices: Tuple[int, ...]
    neighbors_num: int
    lower_neighbors_num_param: int
    selected_node: int
    depot_is_hard_feasible: bool
    depot_in_upper_candidates: bool
    depot_in_lower_candidates: bool
    upper_candidates_are_hard_feasible: bool
    lower_candidates_are_hard_feasible: bool


@dataclass
class TracedCVRPStep:
    step_index: int
    model: UpperStepTrace
    candidates: CandidateSpaceRecord
    cost_diagnostics: Optional[CostProxyAlignment] = None


@dataclass
class CVRPTrace:
    static: UpperStaticTrace
    steps: List[TracedCVRPStep]
    env_params: Dict[str, Any]
    num_customers: int
    coordinate_scale: float
    coordinate_offset: np.ndarray
    top_k: int
    original_cost_matrix: Optional[np.ndarray] = None
    proxy_distances: Optional[np.ndarray] = None


@dataclass
class TracedCVRPSolveResult:
    routes: List[List[int]]
    selected_sequence: List[int]
    normalized_distance: float
    trace: Optional[CVRPTrace] = None


def _pre_upper_candidates(env: Any, state: Any, step_index: int) -> _PreUpperCandidates:
    """Snapshot hard constraints and static reduction before get_upper_input."""

    with torch.no_grad():
        if env.ninf_mask.shape[0] != 1:
            raise ValueError("CVRPTrace currently supports batch_size=1 only.")
        eps = float(getattr(env, "round_error_epsilon", 1e-5))
        hard_mask = env.ninf_mask[0] >= 0
        visited_flag = env.visited_ninf_flag[0] < 0
        demand_too_large = (env.load[:, None] + eps < env.depot_node_demand)[0]
        hard_excluded = ~hard_mask
        visited_excluded = hard_excluded & visited_flag
        capacity_excluded = hard_excluded & (~visited_flag) & demand_too_large
        other_excluded = hard_excluded & ~visited_excluded & ~capacity_excluded
        static_reduction_excluded = (
            hard_mask
            & torch.isinf(env.cur_dist[0])
            & torch.isfinite(env.cur_dist_clone[0])
        )
        pre_fallback_count = int((env.cur_dist[0] < 2).sum().item())
        n_nodes = int(env.depot_node_xy.shape[1])
        return _PreUpperCandidates(
            step_index=int(step_index),
            selected_count=int(getattr(state, "selected_count", -1)),
            current_node=int(state.current_node.detach().view(-1)[0].item()),
            all_nodes=tuple(range(n_nodes)),
            hard_feasible_nodes=_mask_nodes(hard_mask),
            visited_excluded_nodes=_mask_nodes(visited_excluded),
            capacity_excluded_nodes=_mask_nodes(capacity_excluded),
            other_hard_excluded_nodes=_mask_nodes(other_excluded),
            static_reduction_excluded_nodes=_mask_nodes(static_reduction_excluded),
            pre_fallback_valid_count=pre_fallback_count,
            fallback_triggered=bool(pre_fallback_count == 0),
        )


def _build_candidate_record(
    env: Any,
    pre: _PreUpperCandidates,
    upper_state: Any,
    lower_state: Any,
    upper_scores: torch.Tensor,
    env_sorted_nodes: Tuple[int, ...],
    selected_node: int,
) -> CandidateSpaceRecord:
    with torch.no_grad():
        upper_mask = upper_state.upper_cur_ninf_mask[0, 0] >= 0
        upper_nodes = _as_node_tuple(
            upper_state.upper_unvisited_index[0][upper_mask]
        )
        scores_cpu = upper_scores.detach().to("cpu").to(torch.float64).reshape(-1)
        scores_list = [float(value) for value in scores_cpu.tolist()]
        if len(scores_list) < len(pre.all_nodes):
            raise RuntimeError(
                f"Upper scores length {len(scores_list)} is smaller than node count {len(pre.all_nodes)}."
            )
        candidate_scores = {node: scores_list[node] for node in upper_nodes}
        candidate_ranking = tuple(
            sorted(upper_nodes, key=lambda node: (-candidate_scores[node], node))
        )

        num_neighbors = int(lower_state.neighbors_num_list[0].item())
        raw_lower = _as_node_tuple(lower_state.lower_neighbors_index[0])
        lower_nodes = raw_lower[:num_neighbors]
        lower_param = int(env.env_params.get("lower_neighbors_num", -1))
        hard_set = set(pre.hard_feasible_nodes)
        depot_hard = 0 in hard_set
        return CandidateSpaceRecord(
            step_index=pre.step_index,
            selected_count=pre.selected_count,
            current_node=pre.current_node,
            all_nodes=pre.all_nodes,
            hard_feasible_nodes=pre.hard_feasible_nodes,
            visited_excluded_nodes=pre.visited_excluded_nodes,
            capacity_excluded_nodes=pre.capacity_excluded_nodes,
            other_hard_excluded_nodes=pre.other_hard_excluded_nodes,
            static_reduction_excluded_nodes=pre.static_reduction_excluded_nodes,
            fallback_triggered=pre.fallback_triggered,
            pre_fallback_valid_count=pre.pre_fallback_valid_count,
            upper_candidate_nodes=upper_nodes,
            upper_valid_count=len(upper_nodes),
            upper_candidate_scores=candidate_scores,
            upper_scores_global=tuple(scores_list),
            upper_candidate_ranking=candidate_ranking,
            env_sorted_nodes=env_sorted_nodes,
            lower_candidate_nodes=lower_nodes,
            lower_padded_indices=raw_lower,
            neighbors_num=num_neighbors,
            lower_neighbors_num_param=lower_param,
            selected_node=int(selected_node),
            depot_is_hard_feasible=bool(depot_hard),
            depot_in_upper_candidates=bool(0 in set(upper_nodes)),
            depot_in_lower_candidates=bool(0 in set(lower_nodes)),
            upper_candidates_are_hard_feasible=bool(set(upper_nodes).issubset(hard_set)),
            lower_candidates_are_hard_feasible=bool(set(lower_nodes).issubset(hard_set)),
        )


def _validate_original_cost(cost_matrix: Any, n_nodes: int) -> np.ndarray:
    raw = np.asarray(cost_matrix)
    if raw.ndim != 2 or raw.shape != (n_nodes, n_nodes):
        raise ValueError(
            f"original_cost_matrix must have shape {(n_nodes, n_nodes)}, got {raw.shape}."
        )
    if raw.dtype.kind not in "biuf":
        raise ValueError("original_cost_matrix must contain real numeric values.")
    matrix = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(matrix)):
        raise ValueError("original_cost_matrix must contain only finite values.")
    # Deliberately keep negative/non-Euclidean values exactly as given.
    return matrix


class CVRPTracer:
    """Run the real CVRP L2R rollout with an optional debug trace.

    ``enabled=False`` is the default and delegates to ``solver.solve`` without
    installing any hooks.  With ``enabled=True`` all native calls and the
    decoding policy are unchanged; only detached observations are recorded.
    """

    def __init__(
        self,
        solver: Any,
        *,
        enabled: bool = False,
        record_steps: Optional[Sequence[int]] = None,
        top_k: int = 5,
    ) -> None:
        self.solver = solver
        self.enabled = bool(enabled)
        if record_steps is not None:
            indices = []
            for index in record_steps:
                if not isinstance(index, (int, np.integer)) or isinstance(index, bool) or index < 0:
                    raise ValueError("record_steps must contain non-negative integers.")
                indices.append(int(index))
            self.record_steps = tuple(sorted(set(indices)))
        else:
            self.record_steps = None
        if not isinstance(top_k, (int, np.integer)) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        self.top_k = int(top_k)

    def solve(
        self,
        coords: Any,
        demands: Any,
        capacity: Any,
        *,
        original_cost_matrix: Optional[Any] = None,
    ) -> TracedCVRPSolveResult:
        if not self.enabled:
            routes = self.solver.solve(coords, demands, capacity)
            sequence = (
                []
                if self.solver.last_selected_sequence is None
                else list(self.solver.last_selected_sequence)
            )
            return TracedCVRPSolveResult(
                routes=[list(route) for route in routes],
                selected_sequence=sequence,
                normalized_distance=float(self.solver.last_normalized_distance),
                trace=None,
            )
        return self._solve_traced(
            coords, demands, capacity, original_cost_matrix=original_cost_matrix
        )

    def _solve_traced(
        self,
        coords: Any,
        demands: Any,
        capacity: Any,
        *,
        original_cost_matrix: Optional[Any] = None,
    ) -> TracedCVRPSolveResult:
        solver = self.solver
        solver.last_routes = None
        solver.last_selected_sequence = None
        solver.last_normalized_distance = None
        solver.last_coordinate_scale = None
        solver.last_coordinate_offset = None

        coords_arr, demands_arr, cap = solver._validate_inputs(coords, demands, capacity)
        num_customers = coords_arr.shape[0] - 1
        n_nodes = num_customers + 1
        if num_customers < 1:
            raise ValueError("CVRP trace requires at least one customer.")
        cost_matrix = None
        proxy_distances = None
        if original_cost_matrix is not None:
            cost_matrix = _validate_original_cost(original_cost_matrix, n_nodes)
            proxy_distances = proxy_distance_matrix(coords_arr)

        # Match L2RSolver.solve exactly (uniform translation + uniform scale).
        xy_min = coords_arr.min(axis=0)
        xy_max = coords_arr.max(axis=0)
        scale = float(np.max(xy_max - xy_min))
        if not np.isfinite(scale):
            raise ValueError("coordinate range is not finite")
        if scale <= 0.0:
            scale = 1.0
        normalized_xy = (coords_arr - xy_min) / scale
        if not np.isfinite(normalized_xy).all():
            raise ValueError("normalized coordinates are not finite")
        normalized_demands = np.clip(demands_arr / cap, 0.0, 1.0)
        validation_data = {
            "depot_xy": torch.from_numpy(
                np.ascontiguousarray(normalized_xy[:1], dtype=np.float32)
            ).unsqueeze(0),
            "node_xy": torch.from_numpy(
                np.ascontiguousarray(normalized_xy[1:], dtype=np.float32)
            ).unsqueeze(0),
            "node_demand": torch.from_numpy(
                np.ascontiguousarray(normalized_demands, dtype=np.float32)
            ).unsqueeze(0),
        }
        max_steps = 2 * num_customers + 2

        solver.upper_model.eval()
        solver.lower_model.eval()
        solver.upper_model.set_decoder_method("greedy")
        solver.lower_model.set_decoder_method("greedy")

        record_filter = None if self.record_steps is None else set(self.record_steps)
        candidate_records: List[CandidateSpaceRecord] = []
        upper_index = 0
        session = UpperTraceSession(
            solver.upper_model, enabled=True, record_steps=self.record_steps
        )
        with torch.no_grad():
            with session:
                solver.env.env_params["problem_size"] = num_customers
                solver.env.load_problems(
                    batch_size=1,
                    problem_size=num_customers,
                    validation_data=validation_data,
                    device=solver.device,
                )
                reset_state, _, _ = solver.env.reset()
                solver.upper_model.pre_forward(reset_state=reset_state)

                state, reward, done = solver.env.pre_step()
                done = bool(done)
                steps = 0
                while not done:
                    if steps >= max_steps:
                        raise RuntimeError(
                            f"L2R inference exceeded {max_steps} steps for "
                            f"{num_customers} customers; aborting"
                        )
                    if state.current_node is not None:
                        want_record = (
                            record_filter is None or upper_index in record_filter
                        )
                        pre = None
                        if want_record:
                            pre = _pre_upper_candidates(solver.env, state, upper_index)
                        state = solver.env.get_upper_input()
                        upper_state = state
                        upper_scores, _, _ = solver.upper_model(upper_state)
                        solver.env.update_cur_scores(upper_scores=upper_scores)
                        env_sorted_nodes = (
                            _as_node_tuple(solver.env.cur_sorted_idx[0])
                            if want_record
                            else ()
                        )
                        state = solver.env.get_lower_transformed_neighbors()
                        lower_state = state
                        selected, _ = solver.lower_model(lower_state)
                        selected = selected.to(solver.device)
                        if want_record and pre is not None:
                            candidate_records.append(
                                _build_candidate_record(
                                    solver.env,
                                    pre,
                                    upper_state,
                                    lower_state,
                                    upper_scores,
                                    env_sorted_nodes,
                                    int(selected[0].item()),
                                )
                            )
                        upper_index += 1
                    else:
                        state = solver.env.get_lower_transformed_neighbors()
                        selected, _ = solver.lower_model(state)
                        selected = selected.to(solver.device)

                    state, reward, done = solver.env.step(selected)
                    done = bool(done)
                    steps += 1

                if reward is None:
                    raise RuntimeError(
                        "L2R environment finished without a travel-distance reward"
                    )
                sequence = [
                    int(node)
                    for node in solver.env.selected_node_list[0]
                    .detach()
                    .to("cpu")
                    .tolist()
                ]
                normalized_distance = float(
                    (-reward.detach().float().mean()).item()
                )

        routes = solver._routes_from_sequence(sequence, num_customers)
        if not math.isfinite(normalized_distance) or normalized_distance < 0.0:
            raise RuntimeError(f"invalid L2R travel distance: {normalized_distance}")

        run = session.run
        if run is None or run.static is None:
            raise RuntimeError("Upper trace session did not capture a run.")
        model_steps = {step.step_index: step for step in run.steps}
        traced_steps: List[TracedCVRPStep] = []
        for candidate in sorted(candidate_records, key=lambda item: item.step_index):
            model_step = model_steps.get(candidate.step_index)
            if model_step is None:
                raise RuntimeError(
                    f"Missing upper model trace for step {candidate.step_index}."
                )
            alignment = None
            if cost_matrix is not None and candidate.hard_feasible_nodes:
                alignment = diagnose_cost_proxy_alignment(
                    cost_matrix,
                    proxy_distances,
                    current_node=candidate.current_node,
                    pool_nodes=candidate.hard_feasible_nodes,
                    kept_nodes=candidate.lower_candidate_nodes,
                    top_k=self.top_k,
                )
            traced_steps.append(
                TracedCVRPStep(
                    step_index=candidate.step_index,
                    model=model_step,
                    candidates=candidate,
                    cost_diagnostics=alignment,
                )
            )

        trace = CVRPTrace(
            static=run.static,
            steps=traced_steps,
            env_params=dict(solver.env.env_params),
            num_customers=num_customers,
            coordinate_scale=scale,
            coordinate_offset=xy_min.copy(),
            top_k=self.top_k,
            original_cost_matrix=None if cost_matrix is None else cost_matrix.copy(),
            proxy_distances=None if proxy_distances is None else proxy_distances.copy(),
        )

        solver.last_routes = routes
        solver.last_selected_sequence = sequence
        solver.last_normalized_distance = normalized_distance
        solver.last_coordinate_scale = scale
        solver.last_coordinate_offset = xy_min.copy()
        return TracedCVRPSolveResult(
            routes=routes,
            selected_sequence=sequence,
            normalized_distance=normalized_distance,
            trace=trace,
        )


__all__ = [
    "CVRPTrace",
    "CVRPTracer",
    "CandidateSpaceRecord",
    "TracedCVRPSolveResult",
    "TracedCVRPStep",
]
