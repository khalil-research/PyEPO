"""Lecture 14 tests: real L2R-CVRP upper-model trace and cost diagnostics."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from pyepo.model.l2r import (
    CVRPTracer,
    CostProxyAlignment,
    UpperTraceSession,
    aafm_official_statistics,
    aafm_stable_reference,
    compatibility_reference,
    diagnose_cost_proxy_alignment,
    proxy_distance_matrix,
)
from pyepo.model.l2r.vrp import _load_l2r_inference

ROOT = Path(__file__).resolve().parents[1]
L2R_ROOT = ROOT / "L2R"
CHECKPOINT = L2R_ROOT / "pretrained" / "cvrp_best.pt"


def make_instance(n_customers: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0.0, 1.0, size=(n_customers + 1, 2))
    demands = rng.integers(1, 10, size=n_customers)
    return coords, demands, 50.0


@pytest.fixture(scope="module")
def l2r_module():
    return _load_l2r_inference(L2R_ROOT)


@pytest.fixture(scope="module")
def solver(l2r_module):
    return l2r_module.L2RSolver(checkpoint_path=str(CHECKPOINT), device="cpu")


@pytest.fixture(scope="module")
def cvrp100_trace(solver):
    coords, demands, cap = make_instance(100, seed=7)
    true_distances = proxy_distance_matrix(coords)
    rng = np.random.default_rng(123)
    noise = rng.normal(0.0, 0.15, size=true_distances.shape)
    noise = 0.5 * (noise + noise.T)
    np.fill_diagonal(noise, 0.0)
    # Deliberately negative and non-Euclidean; diagnostics must keep it raw.
    original_cost = true_distances - 1.0 + noise
    # Make the proxy-farthest node from the depot very attractive in true cost,
    # so the proxy-distance preprocessing can screen it out (for diagnostics).
    far_node = 1 + int(np.argmax(true_distances[0, 1:]))
    original_cost[0, far_node] = -100.0
    original_cost[far_node, 0] = -100.0
    result = CVRPTracer(solver, enabled=True, top_k=5).solve(
        coords, demands, cap, original_cost_matrix=original_cost
    )
    return {
        "coords": coords,
        "demands": demands,
        "capacity": cap,
        "original_cost": original_cost,
        "true_distances": true_distances,
        "result": result,
    }


def test_trace_is_off_by_default_and_matches_plain_solve(solver):
    coords, demands, cap = make_instance(10, seed=7)
    routes_plain = solver.solve(coords, demands, cap)
    seq_plain = list(solver.last_selected_sequence)
    dist_plain = float(solver.last_normalized_distance)

    tracer = CVRPTracer(solver)
    assert tracer.enabled is False
    plain_result = tracer.solve(coords, demands, cap)
    assert plain_result.trace is None
    assert plain_result.routes == routes_plain
    assert plain_result.selected_sequence == seq_plain
    assert plain_result.normalized_distance == pytest.approx(dist_plain)

    traced = CVRPTracer(solver, enabled=True, record_steps=[0, 2]).solve(
        coords, demands, cap
    )
    assert traced.trace is not None
    assert traced.routes == routes_plain
    assert traced.selected_sequence == seq_plain
    assert traced.normalized_distance == pytest.approx(dist_plain)
    assert [step.step_index for step in traced.trace.steps] == [0, 2]
    assert all(
        step.model.step_index == step.step_index for step in traced.trace.steps
    )

    # Hooks and the temporary pre_forward wrapper must be gone after tracing.
    routes_after = solver.solve(coords, demands, cap)
    assert routes_after == routes_plain


def test_qkv_shapes_and_static_cache_real_checkpoint(cvrp100_trace):
    trace = cvrp100_trace["result"].trace
    static = trace.static
    assert static.global_features.shape == (1, 101, 3)
    assert static.global_embedding.shape == (1, 101, 128)
    assert static.cached_k.shape == (1, 101, 128)
    assert static.cached_v.shape == (1, 101, 128)
    assert static.single_head_key.shape == (1, 101, 128)
    assert static.embedding_call_count == 1
    assert torch.allclose(static.global_embedding, static.single_head_key)
    assert math.isclose(static.log_scale, math.log2(100), rel_tol=0, abs_tol=1e-12)
    assert len(trace.steps) > 0

    for step in trace.steps:
        m = step.model
        idx = m.candidate_indices[0]
        n_candidates = len(idx)
        assert m.query_input.shape == (1, 1, 129)
        assert m.query.shape == (1, 1, 128)
        assert m.current_embedding.shape == (1, 1, 128)
        assert m.candidate_k.shape == (1, n_candidates, 128)
        assert m.candidate_v.shape == (1, n_candidates, 128)
        assert m.candidate_embeddings.shape == (1, n_candidates, 128)
        assert m.upper_scores.shape == (1, 101)
        assert m.true_selected.shape == (1,)
        assert m.candidate_distances.shape == (1, 1, n_candidates)
        assert m.candidate_mask.shape == (1, 1, n_candidates)

        # Dynamic query really is concatenation of encoded node + current load.
        assert torch.allclose(m.query_input[..., :-1], m.current_embedding)
        assert torch.allclose(
            m.query_input[..., -1], m.load.to(m.query_input.dtype).reshape(1, 1)
        )
        # Candidate K/V/embeddings are exactly entries of the static caches.
        assert torch.allclose(
            m.candidate_k[0], static.cached_k[0, idx]
        )
        assert torch.allclose(
            m.candidate_v[0], static.cached_v[0, idx]
        )
        assert torch.allclose(
            m.candidate_embeddings[0], static.single_head_key[0, idx]
        )
        assert all(m.static_cache_unchanged.values())
        assert all(m.static_cache_identity.values())


def test_dynamic_query_changes_with_load_but_static_cache_does_not(solver):
    coords, demands, cap = make_instance(5, seed=11)
    xy_min = coords.min(axis=0)
    xy_max = coords.max(axis=0)
    scale = float(np.max(xy_max - xy_min))
    normalized = (coords - xy_min) / scale
    normalized_demands = np.clip(demands / cap, 0.0, 1.0)
    validation_data = {
        "depot_xy": torch.from_numpy(
            np.ascontiguousarray(normalized[:1], dtype=np.float32)
        ).unsqueeze(0),
        "node_xy": torch.from_numpy(
            np.ascontiguousarray(normalized[1:], dtype=np.float32)
        ).unsqueeze(0),
        "node_demand": torch.from_numpy(
            np.ascontiguousarray(normalized_demands, dtype=np.float32)
        ).unsqueeze(0),
    }
    env = solver.env
    solver.upper_model.eval()
    solver.lower_model.eval()
    solver.upper_model.set_decoder_method("greedy")
    solver.lower_model.set_decoder_method("greedy")
    with torch.no_grad():
        with UpperTraceSession(solver.upper_model, enabled=True) as session:
            env.env_params["problem_size"] = 5
            env.load_problems(
                batch_size=1,
                problem_size=5,
                validation_data=validation_data,
                device=solver.device,
            )
            reset_state, _, _ = env.reset()
            solver.upper_model.pre_forward(reset_state=reset_state)
            state, _, _ = env.pre_step()
            state = env.get_lower_transformed_neighbors()
            selected, _ = solver.lower_model(state)
            selected = selected.to(solver.device)
            state, _, _ = env.step(selected)
            assert int(state.current_node[0].item()) == 0
            state = env.get_upper_input()
            solver.upper_model(state)
            saved_load = state.load.detach().clone()
            state.load = torch.full_like(state.load, 0.5)
            solver.upper_model(state)
            state.load = saved_load

    steps = session.steps
    assert len(steps) == 2
    first, second = steps
    assert first.static_cache_unchanged == {"embedding": True, "k": True, "v": True, "single_head_key": True}
    assert second.static_cache_unchanged == first.static_cache_unchanged
    assert float(second.query_input[0, 0, -1]) == pytest.approx(0.5, abs=1e-6)
    assert float(first.query_input[0, 0, -1]) == pytest.approx(
        float(saved_load[0].item()), abs=1e-6
    )
    assert torch.allclose(first.current_embedding, second.current_embedding)
    assert torch.allclose(first.candidate_k, second.candidate_k)
    assert torch.allclose(first.candidate_v, second.candidate_v)
    assert torch.allclose(first.candidate_embeddings, second.candidate_embeddings)
    assert not torch.allclose(first.query, second.query)
    assert not torch.allclose(first.query_input, second.query_input)


def test_aafm_formula_reference_and_bias_real_trace(cvrp100_trace):
    trace = cvrp100_trace["result"].trace
    for step in trace.steps:
        a = step.model.attention
        assert a.finite
        assert math.isfinite(a.official_formula_max_abs_error)
        assert math.isfinite(a.stable_reference_max_abs_error)
        assert a.official_formula_max_abs_error <= 1e-5
        assert a.stable_reference_max_abs_error <= 1e-4
        assert torch.allclose(a.sigmoid_query, torch.sigmoid(a.query), atol=1e-6, rtol=1e-5)
        assert torch.allclose(
            a.context, a.sigmoid_query * a.weighted_value, atol=1e-6, rtol=1e-5
        )
        assert torch.allclose(
            a.weighted_value, a.numerator / a.denominator, atol=1e-6, rtol=1e-5
        )
        assert torch.allclose(
            a.adaptation_bias,
            -a.log_scale * a.alpha_attn * step.model.candidate_distances,
            atol=1e-6,
            rtol=1e-5,
        )
        assert torch.allclose(
            a.effective_bias,
            a.adaptation_bias + a.ninf_mask,
            atol=0.0,
            rtol=0.0,
        )
        assert a.has_mask is True
        assert torch.all(
            torch.isfinite(a.numerator) & torch.isfinite(a.denominator)
        )
        assert math.isclose(a.log_scale, trace.static.log_scale, rel_tol=0, abs_tol=1e-12)
        assert a.alpha_attn == pytest.approx(trace.static.alpha_attn)
        assert torch.isfinite(a.adaptation_bias).all()
        # The official candidate set is already filtered; its mask is zero
        # here (real -inf masks are exercised by the synthetic tests).
        assert torch.isfinite(a.effective_bias).all()


def test_aafm_official_vs_stable_reference_synthetic(solver):
    torch.manual_seed(0)
    q = torch.randn(2, 1, 8)
    k = torch.randn(2, 4, 8)
    v = torch.randn(2, 4, 8)
    bias = torch.randn(2, 1, 4) - 2.0
    mask = torch.tensor(
        [[[0.0, 0.0, float("-inf"), 0.0]], [[0.0, 0.0, 0.0, float("-inf")]]]
    )
    official_aafm = type(solver.upper_model).forward.__globals__[
        "adaptation_attention_free_module"
    ]
    with torch.no_grad():
        official_out = official_aafm(q, k, v, bias, ninf_mask=mask)
        stats = aafm_official_statistics(q, k, v, bias, mask)
        stable = aafm_stable_reference(q, k, v, bias, mask)
    assert official_out.shape == (2, 1, 8)
    assert torch.isfinite(official_out).all()
    assert torch.allclose(stats.context, official_out, atol=1e-6, rtol=1e-5)
    assert torch.allclose(stable.context, official_out.to(torch.float64), atol=1e-6, rtol=1e-4)
    assert torch.allclose(
        stable.weighted_value,
        stats.weighted_value.to(torch.float64),
        atol=1e-6,
        rtol=1e-4,
    )
    assert stable.weights.shape == (2, 1, 4, 8)
    assert torch.allclose(stable.weights.sum(dim=2), torch.ones(2, 1, 8, dtype=torch.float64))
    assert stable.weights[0, 0, 2].abs().max() == 0.0
    assert stable.weights[1, 0, 3].abs().max() == 0.0


def test_compatibility_formula_raw_embedding_and_global_scores(cvrp100_trace):
    trace = cvrp100_trace["result"].trace
    static = trace.static
    for step in trace.steps:
        m = step.model
        c = m.compatibility
        idx = m.candidate_indices
        assert c.finite
        assert c.max_recompute_error <= 1e-5
        assert c.alpha_com == pytest.approx(static.alpha_com)
        assert math.isclose(c.log_scale, static.log_scale, rel_tol=0, abs_tol=1e-12)
        assert math.isclose(c.sqrt_embedding_dim, math.sqrt(128), rel_tol=0, abs_tol=1e-12)
        assert math.isclose(c.logit_clipping, 10.0, rel_tol=0, abs_tol=1e-12)
        raw_emb = static.single_head_key[0, idx[0]]
        assert torch.allclose(c.candidate_embeddings[0], raw_emb)
        # Confirm source behaviour: compatibility uses raw embedding, not Wk(H).
        assert not torch.allclose(c.candidate_embeddings[0], m.candidate_k[0], atol=1e-6)
        assert torch.allclose(
            c.dot_product,
            torch.matmul(c.context, c.candidate_embeddings.transpose(1, 2)),
            atol=1e-5,
            rtol=1e-5,
        )
        assert torch.allclose(
            c.scaled_score, c.dot_product / c.sqrt_embedding_dim, atol=1e-6, rtol=1e-5
        )
        assert torch.allclose(
            c.compatibility_bias,
            -c.log_scale * c.alpha_com * m.candidate_distances,
            atol=1e-6,
            rtol=1e-5,
        )
        assert torch.allclose(
            c.logits_before_tanh,
            c.scaled_score + c.compatibility_bias,
            atol=1e-6,
            rtol=1e-5,
        )
        assert torch.allclose(
            c.logits_after_tanh,
            c.logit_clipping * torch.tanh(c.logits_before_tanh),
            atol=1e-6,
            rtol=1e-5,
        )
        assert torch.allclose(
            c.masked_logits, c.logits_after_tanh + c.mask, atol=0.0, rtol=0.0
        )
        assert torch.allclose(
            c.probabilities, torch.softmax(c.masked_logits, dim=-1).squeeze(1),
            atol=1e-6, rtol=1e-5,
        )
        assert torch.allclose(
            c.probability_sums, torch.ones_like(c.probability_sums), atol=1e-6, rtol=0.0
        )
        assert c.global_scores is not None
        global_scores = c.global_scores[0]
        assert torch.allclose(global_scores[idx[0]], c.probabilities[0], atol=1e-6, rtol=1e-5)
        assert torch.allclose(global_scores, m.upper_scores[0], atol=1e-6, rtol=1e-5)
        non_candidate = torch.ones(101, dtype=torch.bool)
        non_candidate[idx[0]] = False
        assert torch.allclose(
            global_scores[non_candidate],
            torch.zeros(int(non_candidate.sum().item()), dtype=global_scores.dtype),
            atol=1e-7,
            rtol=0.0,
        )


def test_compatibility_reference_mask_synthetic():
    q_out = torch.tensor([[[1.0, -1.0, 0.5]]])
    nodes = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]])
    bias = torch.tensor([[[0.0, 0.0, 0.0]]])
    mask = torch.tensor([[[0.0, float("-inf"), 0.0]]])
    ref = compatibility_reference(
        q_out, nodes, bias, mask, sqrt_embedding_dim=math.sqrt(3), logit_clipping=10.0
    )
    probs = ref.probabilities.squeeze(1)
    assert probs.shape == (1, 3)
    assert torch.isfinite(probs).all()
    assert probs[0, 1].item() == 0.0
    assert probs.sum(dim=-1).item() == pytest.approx(1.0, abs=1e-6)
    assert torch.allclose(
        ref.masked_logits, ref.logits_after_tanh + mask, atol=0.0, rtol=0.0
    )
    assert torch.allclose(
        ref.dot_product, torch.matmul(q_out, nodes.transpose(1, 2))
    )


def test_candidate_space_tracking_real_cvrp100(cvrp100_trace):
    trace = cvrp100_trace["result"].trace
    n_nodes = 101
    assert len(trace.steps) > 10
    saw_depot_lower = False
    saw_visited_excluded = False
    for expected_index, step in enumerate(trace.steps):
        rec = step.candidates
        assert step.step_index == expected_index
        assert rec.step_index == expected_index
        assert step.model.step_index == expected_index
        assert rec.all_nodes == tuple(range(n_nodes))
        hard = set(rec.hard_feasible_nodes)
        visited = set(rec.visited_excluded_nodes)
        capacity = set(rec.capacity_excluded_nodes)
        other = set(rec.other_hard_excluded_nodes)
        reduction = set(rec.static_reduction_excluded_nodes)
        upper = set(rec.upper_candidate_nodes)
        lower = set(rec.lower_candidate_nodes)
        assert len(visited) + len(capacity) + len(other) + len(hard) == n_nodes
        assert visited.isdisjoint(hard) and capacity.isdisjoint(hard)
        assert other.isdisjoint(hard) and visited.isdisjoint(capacity)
        assert reduction.issubset(hard)
        assert reduction.isdisjoint(upper)
        assert upper.issubset(hard) and lower.issubset(hard)
        assert rec.upper_candidates_are_hard_feasible
        assert rec.lower_candidates_are_hard_feasible
        assert rec.fallback_triggered == (rec.pre_fallback_valid_count == 0)
        assert rec.upper_valid_count == len(rec.upper_candidate_nodes)
        assert rec.neighbors_num == min(rec.upper_valid_count, 50)
        assert rec.lower_neighbors_num_param == 50
        assert len(rec.lower_candidate_nodes) <= 50
        assert rec.lower_padded_indices[: rec.neighbors_num] == rec.lower_candidate_nodes
        assert rec.selected_node in lower
        assert rec.depot_is_hard_feasible == (0 in hard)
        assert rec.depot_in_upper_candidates == (0 in upper)
        assert rec.depot_in_lower_candidates == (0 in lower)
        assert set(rec.upper_candidate_scores) == upper
        expected_ranking = tuple(
            sorted(upper, key=lambda node: (-rec.upper_candidate_scores[node], node))
        )
        assert rec.upper_candidate_ranking == expected_ranking
        assert len(rec.upper_scores_global) == n_nodes
        for node in reduction:
            assert node in hard
            assert node not in upper
        if visited:
            saw_visited_excluded = True
        if rec.depot_in_lower_candidates:
            saw_depot_lower = True
        assert all(step.model.static_cache_unchanged.values())

    first = trace.steps[0].candidates
    assert first.current_node == 0
    assert first.selected_count == 1
    assert first.depot_is_hard_feasible is False
    assert first.depot_in_upper_candidates is False
    assert first.depot_in_lower_candidates is False
    assert first.upper_valid_count == 90  # 100 customers - 10% static reduction
    assert len(first.static_reduction_excluded_nodes) == 10
    assert first.neighbors_num == 50
    assert first.fallback_triggered is False
    assert saw_depot_lower is True
    assert saw_visited_excluded is True


def test_hard_capacity_exclusion_from_real_env(solver):
    rng = np.random.default_rng(3)
    coords = rng.uniform(0.0, 1.0, size=(7, 2))
    demands = np.full(6, 9.0)
    result = CVRPTracer(solver, enabled=True).solve(coords, demands, 10.0)
    assert result.trace is not None
    saw_capacity_exclusion = False
    for step in result.trace.steps:
        rec = step.candidates
        cap = set(rec.capacity_excluded_nodes)
        if cap:
            saw_capacity_exclusion = True
            assert cap.isdisjoint(set(rec.hard_feasible_nodes))
            assert cap.isdisjoint(set(rec.upper_candidate_nodes))
            assert cap.isdisjoint(set(rec.lower_candidate_nodes))
        assert rec.selected_node in set(rec.lower_candidate_nodes)
    assert saw_capacity_exclusion is True


def test_static_reduction_fallback_real_env(solver):
    old = solver.env.env_params.get("reduction_percentage")
    solver.env.env_params["reduction_percentage"] = 1.0
    try:
        rng = np.random.default_rng(7)
        coords = rng.uniform(0.0, 1.0, size=(3, 2))
        demands = np.array([1.0, 1.0])
        result = CVRPTracer(solver, enabled=True).solve(coords, demands, 50.0)
        assert result.trace is not None
        first = result.trace.steps[0].candidates
        assert first.fallback_triggered is True
        assert first.pre_fallback_valid_count == 0
        assert first.static_reduction_excluded_nodes == (1, 2)
        assert first.hard_feasible_nodes == (1, 2)
        assert first.upper_valid_count == 1
        assert len(first.lower_candidate_nodes) == 1
        assert set(first.upper_candidate_nodes).issubset({1, 2})
        assert set(first.lower_candidate_nodes).issubset({1, 2})
    finally:
        if old is None:
            solver.env.env_params.pop("reduction_percentage", None)
        else:
            solver.env.env_params["reduction_percentage"] = old


def test_cost_proxy_alignment_synthetic_and_negative_non_euclidean():
    C = np.array(
        [
            [0.0, 3.0, 1.0, 4.0, 2.0],
            [3.0, 0.0, 10.0, 1.0, 1.0],
            [1.0, 10.0, 0.0, 9.0, 8.0],
            [4.0, 1.0, 9.0, 0.0, 7.0],
            [2.0, 1.0, 8.0, 7.0, 0.0],
        ]
    )
    D = np.array(
        [
            [0.0, 1.0, 3.0, 2.0, 4.0],
            [1.0, 0.0, 2.0, 4.0, 3.0],
            [3.0, 2.0, 0.0, 1.0, 4.0],
            [2.0, 4.0, 1.0, 0.0, 3.0],
            [4.0, 3.0, 4.0, 3.0, 0.0],
        ]
    )
    C_before = C.copy()
    D_before = D.copy()
    align = diagnose_cost_proxy_alignment(
        C, D, current_node=0, pool_nodes=[4, 3, 2, 1], kept_nodes=[1, 2], top_k=2
    )
    assert isinstance(align, CostProxyAlignment)
    assert align.pool_nodes == (1, 2, 3, 4)
    assert align.true_ranking == (2, 4, 1, 3)
    assert align.proxy_ranking == (1, 3, 2, 4)
    assert align.true_top_k == (2, 4)
    assert align.proxy_top_k == (1, 3)
    assert align.top_k_overlap_nodes == ()
    assert align.top_k_overlap_count == 0
    assert align.top_k_overlap_ratio == 0.0
    assert align.screened_out_true_top_k == (4,)
    assert align.any_true_top_k_screened_out is True
    assert align.kendall_tau is not None and align.kendall_tau < 0
    assert align.spearman_rho is not None and align.spearman_rho < 0
    assert np.array_equal(C, C_before)
    assert np.array_equal(D, D_before)

    align3 = diagnose_cost_proxy_alignment(
        C, D, current_node=0, pool_nodes=[1, 2, 3, 4], kept_nodes=[1, 2, 3], top_k=3
    )
    assert align3.true_top_k == (2, 4, 1)
    assert align3.proxy_top_k == (1, 3, 2)
    assert align3.top_k_overlap_nodes == (1, 2)
    assert align3.top_k_overlap_ratio == pytest.approx(2 / 3)
    assert align3.screened_out_true_top_k == (4,)

    # Negative costs and a non-Euclidean matrix are retained, never clipped.
    C_neg = np.array(
        [
            [0.0, -5.0, 1.0, 10.0],
            [-5.0, 0.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 10.0],
            [10.0, 1.0, 10.0, 0.0],
        ]
    )
    D_neg = np.array(
        [
            [0.0, 2.0, 1.0, 3.0],
            [2.0, 0.0, 1.0, 2.0],
            [1.0, 1.0, 0.0, 2.0],
            [3.0, 2.0, 2.0, 0.0],
        ]
    )
    C_neg_before = C_neg.copy()
    neg = diagnose_cost_proxy_alignment(
        C_neg, D_neg, current_node=0, pool_nodes=[1, 2, 3], top_k=2
    )
    assert neg.true_costs == (-5.0, 1.0, 10.0)
    assert min(neg.true_costs) < 0.0
    assert neg.true_ranking == (1, 2, 3)
    # Triangle inequality is violated by C_neg; it is accepted unchanged.
    assert C_neg[0, 3] > C_neg[0, 1] + C_neg[1, 3]
    assert np.array_equal(C_neg, C_neg_before)
    with pytest.raises(ValueError):
        diagnose_cost_proxy_alignment(
            np.array([[0.0, np.nan], [np.nan, 0.0]]),
            np.zeros((2, 2)),
            current_node=0,
            pool_nodes=[1],
        )


def test_real_cost_diagnostics_integration(cvrp100_trace):
    result = cvrp100_trace["result"]
    trace = result.trace
    original_cost = cvrp100_trace["original_cost"]
    proxy_D = cvrp100_trace["true_distances"]
    coords = cvrp100_trace["coords"]
    assert np.any(original_cost < 0.0)
    assert trace.original_cost_matrix is not None
    assert np.array_equal(trace.original_cost_matrix, original_cost)
    assert trace.proxy_distances is not None
    assert np.allclose(trace.proxy_distances, proxy_distance_matrix(coords))
    assert trace.original_cost_matrix is not original_cost

    saw_negative_true_cost = False
    saw_screened = False
    for step in trace.steps:
        diag = step.cost_diagnostics
        assert diag is not None
        rec = step.candidates
        assert diag.current_node == rec.current_node
        assert diag.pool_nodes == rec.hard_feasible_nodes
        assert diag.kept_nodes == tuple(sorted(rec.lower_candidate_nodes))
        assert diag.top_k == 5
        assert len(diag.true_costs) == len(rec.hard_feasible_nodes)
        assert len(diag.proxy_distances) == len(rec.hard_feasible_nodes)
        for node, cost, proxy in zip(rec.hard_feasible_nodes, diag.true_costs, diag.proxy_distances):
            assert cost == pytest.approx(float(original_cost[rec.current_node, node]))
            assert proxy == pytest.approx(float(proxy_D[rec.current_node, node]))
            if cost < 0.0:
                saw_negative_true_cost = True
        assert diag.top_k_overlap_count == len(diag.top_k_overlap_nodes)
        assert diag.top_k_overlap_ratio == pytest.approx(
            diag.top_k_overlap_count / diag.k_effective
        )
        assert diag.screened_out_true_top_k == tuple(
            node for node in diag.true_top_k if node not in set(diag.kept_nodes)
        )
        if diag.any_true_top_k_screened_out:
            saw_screened = True
        for value in (diag.kendall_tau, diag.spearman_rho):
            assert value is None or math.isfinite(value)
    assert saw_negative_true_cost is True
    assert saw_screened is True

    # Diagnostics are read-only: the original cost matrix is unchanged.
    assert np.array_equal(original_cost, cvrp100_trace["original_cost"])
