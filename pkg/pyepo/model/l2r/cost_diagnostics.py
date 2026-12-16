"""Offline diagnostics comparing true costs with proxy geometric distances.

This module is deliberately read-only.  It never clips, shifts, symmetrises or
otherwise repairs the cost matrix: negative and non-Euclidean costs are kept
exactly as supplied for diagnostic ranking.  It does not feed costs into the
official L2R network.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple
import math
import warnings

import numpy as np
from scipy.stats import kendalltau, spearmanr


def _as_real_matrix(values, name: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 2:
        raise ValueError(f"{name} must be a 2D matrix, got shape {raw.shape}.")
    if raw.shape[0] != raw.shape[1]:
        raise ValueError(f"{name} must be square, got shape {raw.shape}.")
    if raw.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain real numeric values.")
    arr = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return arr


def proxy_distance_matrix(coords) -> np.ndarray:
    """Return the full Euclidean distance matrix of ``coords`` (n, 2)."""

    xy = np.asarray(coords, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError(f"coords must have shape (n, 2), got {xy.shape}.")
    if xy.shape[0] == 0:
        raise ValueError("coords must contain at least one node.")
    if not np.all(np.isfinite(xy)):
        raise ValueError("coords must contain only finite values.")
    diff = xy[:, None, :] - xy[None, :, :]
    distances = np.sqrt(np.sum(diff * diff, axis=-1))
    np.fill_diagonal(distances, 0.0)
    return distances


@dataclass(frozen=True)
class CostProxyAlignment:
    """Comparison of true costs and proxy distances for one decision state.

    ``true_costs`` / ``proxy_distances`` correspond position-wise to
    ``pool_nodes`` ordered by ascending global node index.  Rankings are tuples
    of global node ids sorted from most preferred to least preferred (ties are
    broken by smaller node id).  ``true_top_k`` is computed on the un-screened
    pool; ``screened_out_true_top_k`` lists true top-k nodes not present in
    ``kept_nodes`` (the candidates actually passed onwards by the solver).
    """

    current_node: int
    pool_nodes: Tuple[int, ...]
    kept_nodes: Tuple[int, ...]
    true_costs: Tuple[float, ...]
    proxy_distances: Tuple[float, ...]
    true_ranking: Tuple[int, ...]
    proxy_ranking: Tuple[int, ...]
    top_k: int
    k_effective: int
    true_top_k: Tuple[int, ...]
    proxy_top_k: Tuple[int, ...]
    top_k_overlap_nodes: Tuple[int, ...]
    top_k_overlap_ratio: float
    kendall_tau: Optional[float]
    spearman_rho: Optional[float]
    screened_out_true_top_k: Tuple[int, ...]

    @property
    def top_k_overlap_count(self) -> int:
        return len(self.top_k_overlap_nodes)

    @property
    def any_true_top_k_screened_out(self) -> bool:
        return bool(self.screened_out_true_top_k)


def _rank_correlation(
    values: np.ndarray, other: np.ndarray
) -> Tuple[Optional[float], Optional[float]]:
    if len(values) < 2:
        return None, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tau = kendalltau(values, other, variant="b")
        rho = spearmanr(values, other)
    tau_value = float(tau.statistic) if np.isfinite(tau.statistic) else None
    rho_value = float(rho.statistic) if np.isfinite(rho.statistic) else None
    return tau_value, rho_value


def diagnose_cost_proxy_alignment(
    cost_matrix,
    proxy_distances,
    *,
    current_node: int,
    pool_nodes: Sequence[int],
    kept_nodes: Optional[Sequence[int]] = None,
    top_k: int = 5,
) -> CostProxyAlignment:
    """Compare true-cost and proxy-distance rankings at a decision state."""

    C = _as_real_matrix(cost_matrix, "cost_matrix")
    D = _as_real_matrix(proxy_distances, "proxy_distances")
    if C.shape != D.shape:
        raise ValueError(
            f"cost_matrix and proxy_distances must have the same shape, got {C.shape} and {D.shape}."
        )

    n = C.shape[0]
    if not isinstance(current_node, (int, np.integer)) or isinstance(current_node, bool):
        raise ValueError("current_node must be an integer node index.")
    current_node = int(current_node)
    if current_node < 0 or current_node >= n:
        raise ValueError(f"current_node {current_node} is outside [0, {n}).")

    if not isinstance(top_k, (int, np.integer)) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    top_k = int(top_k)

    pool = list(pool_nodes)
    if not pool:
        raise ValueError("pool_nodes must contain at least one node.")
    pool_tuples = list(pool)
    for node in pool_tuples:
        if not isinstance(node, (int, np.integer)) or isinstance(node, bool):
            raise ValueError("pool_nodes must contain integer node indices.")
        if int(node) < 0 or int(node) >= n:
            raise ValueError(f"pool node {node} is outside [0, {n}).")
    if len(set(int(node) for node in pool_tuples)) != len(pool_tuples):
        raise ValueError("pool_nodes must not contain duplicates.")
    pool_sorted = tuple(sorted(int(node) for node in pool_tuples))
    if current_node in pool_sorted:
        raise ValueError("pool_nodes must not contain current_node.")

    if kept_nodes is None:
        kept_sorted = pool_sorted
    else:
        kept_list = []
        for node in kept_nodes:
            if not isinstance(node, (int, np.integer)) or isinstance(node, bool):
                raise ValueError("kept_nodes must contain integer node indices.")
            kept_list.append(int(node))
        if len(set(kept_list)) != len(kept_list):
            raise ValueError("kept_nodes must not contain duplicates.")
        if not set(kept_list).issubset(set(pool_sorted)):
            raise ValueError("kept_nodes must be a subset of pool_nodes.")
        kept_sorted = tuple(sorted(kept_list))

    true_costs = tuple(float(C[current_node, node]) for node in pool_sorted)
    proxy = tuple(float(D[current_node, node]) for node in pool_sorted)
    cost_by_node: Dict[int, float] = dict(zip(pool_sorted, true_costs))
    proxy_by_node: Dict[int, float] = dict(zip(pool_sorted, proxy))

    true_ranking = tuple(
        sorted(pool_sorted, key=lambda node: (cost_by_node[node], node))
    )
    proxy_ranking = tuple(
        sorted(pool_sorted, key=lambda node: (proxy_by_node[node], node))
    )
    k_effective = min(top_k, len(pool_sorted))
    true_top_k = true_ranking[:k_effective]
    proxy_top_k = proxy_ranking[:k_effective]
    overlap = tuple(sorted(set(true_top_k).intersection(proxy_top_k)))
    kept_set = set(kept_sorted)
    screened = tuple(node for node in true_top_k if node not in kept_set)
    tau, rho = _rank_correlation(
        np.asarray(true_costs, dtype=np.float64),
        np.asarray(proxy, dtype=np.float64),
    )

    return CostProxyAlignment(
        current_node=current_node,
        pool_nodes=pool_sorted,
        kept_nodes=kept_sorted,
        true_costs=true_costs,
        proxy_distances=proxy,
        true_ranking=true_ranking,
        proxy_ranking=proxy_ranking,
        top_k=top_k,
        k_effective=k_effective,
        true_top_k=true_top_k,
        proxy_top_k=proxy_top_k,
        top_k_overlap_nodes=overlap,
        top_k_overlap_ratio=float(len(overlap) / k_effective),
        kendall_tau=tau,
        spearman_rho=rho,
        screened_out_true_top_k=screened,
    )


__all__ = [
    "CostProxyAlignment",
    "diagnose_cost_proxy_alignment",
    "proxy_distance_matrix",
]
