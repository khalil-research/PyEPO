"""Lecture 13: CVRP input adapter and official L2R input/embedding checks.

The first half tests the adapter with NumPy only.  The second half loads the
official L2R-CVRP Environment and Upper/Lower models from the bundled (or
sibling) L2R checkout and exercises their real forward paths under hooks.
Those checks use the real pretrained checkpoint when it is available; the
model weights are never modified.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from pyepo.model.l2r import (
    CVRPInput,
    GlobalNormalization,
    NormalizedDemands,
    normalize_coordinates,
    normalize_demands,
    normalize_global_coordinates,
    prepare_cvrp_input,
)
from pyepo.model.l2r.vrp import _load_l2r_inference

PYEPO_ROOT = Path(__file__).resolve().parents[1]
_EXTERNAL_L2R_ROOT = PYEPO_ROOT.parent / "L2R"
L2R_ROOT = (
    _EXTERNAL_L2R_ROOT
    if (_EXTERNAL_L2R_ROOT / "pretrained").is_dir()
    else PYEPO_ROOT / "L2R"
)
CHECKPOINT = L2R_ROOT / "pretrained" / "cvrp_best.pt"
DEVICE = torch.device("cpu")


def random_instance(seed=13, num_customers=100, low=-5.0, high=7.0):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(low, high, size=(num_customers + 1, 2))
    demands = rng.integers(1, 10, size=num_customers).astype(np.float64)
    return coords, demands, 50.0


def pairwise(points):
    points = np.asarray(points, dtype=np.float64)
    delta = points[:, None, :] - points[None, :, :]
    return np.sqrt(np.sum(delta * delta, axis=2))


# ---------------------------------------------------------------------------
# Phase A: global coordinate normalization
# ---------------------------------------------------------------------------


def test_global_normalization_uses_one_uniform_scale_and_is_private():
    coords = np.array(
        [[-3.0, 4.0], [5.0, -2.0], [1.0, 7.0], [-1.0, 0.0]]
    )
    coords_before = coords.copy()

    result = normalize_coordinates(coords)

    assert isinstance(result, GlobalNormalization)
    assert result.coordinates.dtype == np.float64
    expected_offset = np.array([-3.0, -2.0])
    expected_scale = 9.0  # max(5 - (-3), 7 - (-2)) = max(8, 9)
    assert np.allclose(result.offset, expected_offset)
    assert result.scale == pytest.approx(expected_scale)
    assert np.allclose(result.normalized_coordinates, (coords - expected_offset) / expected_scale)
    assert result.normalized_coordinates.shape == (4, 2)
    assert result.degenerate is False
    assert np.array_equal(coords, coords_before)
    assert normalize_coordinates is normalize_global_coordinates


def test_global_normalization_preserves_distance_ratios_and_angles():
    rng = np.random.default_rng(101)
    coords = rng.normal(loc=20.0, scale=15.0, size=(12, 2))
    normalized = normalize_global_coordinates(coords)
    original_dist = pairwise(coords)
    normalized_dist = pairwise(normalized.normalized_coordinates)

    assert np.allclose(
        normalized_dist * normalized.scale,
        original_dist,
        rtol=1e-12,
        atol=1e-12,
    )
    # Both coordinate axes use the same scale, so angles are unchanged too.
    i, j, k = 0, 3, 7
    v1 = coords[j] - coords[i]
    v2 = coords[k] - coords[i]
    w1 = normalized.normalized_coordinates[j] - normalized.normalized_coordinates[i]
    w2 = normalized.normalized_coordinates[k] - normalized.normalized_coordinates[i]
    cos_original = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    cos_normalized = np.dot(w1, w2) / (np.linalg.norm(w1) * np.linalg.norm(w2))
    assert cos_normalized == pytest.approx(cos_original, abs=1e-12)
    # The Depot is not forced to the origin; it receives the same transform.
    assert not np.allclose(normalized.normalized_coordinates[0], 0.0)


def test_global_normalization_degenerate_all_same_coordinates_is_finite():
    point = np.array([-12.5, 3.25])
    coords = np.tile(point, (6, 1))
    result = normalize_global_coordinates(coords)

    assert result.degenerate is True
    assert result.scale == 1.0
    assert np.allclose(result.offset, point)
    assert np.allclose(result.normalized_coordinates, 0.0)
    assert np.isfinite(result.normalized_coordinates).all()
    assert np.isfinite(result.scale)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((4, 3)),
        np.zeros((1, 2)),
        np.array([[0.0, 0.0], [np.nan, 1.0]]),
        np.array([[0.0, 0.0], [1.0, np.inf]]),
        np.array([[0.0, 0.0], [1.0, 1.0]], dtype=complex),
        ["a", "b"],
    ],
)
def test_global_normalization_rejects_invalid_coordinates(bad):
    with pytest.raises(ValueError):
        normalize_global_coordinates(bad)


# ---------------------------------------------------------------------------
# Phase B/C: demand normalization and the input adapter
# ---------------------------------------------------------------------------


def test_demand_normalization_customer_only_and_with_depot_are_distinct():
    demands = np.array([12.5, 25.0, 0.0, 50.0])
    normalized = normalize_demands(demands, 50.0)
    assert isinstance(normalized, NormalizedDemands)
    assert normalized.shape == (4,)
    assert np.allclose(normalized, demands / 50.0)
    assert normalized.include_depot is False
    assert np.allclose(normalized.raw_demands, demands)
    assert normalized.capacity == 50.0

    with_depot = np.concatenate(([0.0], demands))
    normalized_depot = normalize_demands(with_depot, 50.0, include_depot=True)
    assert normalized_depot.shape == (5,)
    assert normalized_depot.include_depot is True
    assert normalized_depot[0] == 0.0
    assert np.allclose(normalized_depot[1:], demands / 50.0)
    assert np.allclose(normalized_depot.raw_demands, with_depot)
    # The conventions are explicit tags, not guessed from array length:
    # treating the same length as customer-only is a different valid request,
    # while the adapter rejects a length that disagrees with the coordinates.
    as_customers = normalize_demands(with_depot, 50.0, include_depot=False)
    assert as_customers.include_depot is False
    assert as_customers.shape == (5,)
    coords = np.zeros((6, 2))
    with pytest.raises(ValueError, match="coords with 6 nodes"):
        prepare_cvrp_input(coords, with_depot, 50.0, DEVICE, include_depot=True)


@pytest.mark.parametrize(
    "demands,capacity,extra",
    [
        (np.array([1.0, -0.1]), 50.0, {}),
        (np.array([1.0, np.nan]), 50.0, {}),
        (np.array([1.0, np.inf]), 50.0, {}),
        (np.array([1.0, 50.1]), 50.0, {}),
        (np.array([[1.0, 2.0]]), 50.0, {}),
        (np.array([1.0, 2.0]), 0.0, {}),
        (np.array([1.0, 2.0]), -3.0, {}),
        (np.array([1.0, 2.0]), np.nan, {}),
        (np.array([1.0, 2.0]), np.inf, {}),
        (np.array([1.0, 2.0]), np.array([50.0, 60.0]), {}),
        (np.array([1.0, 2.0]), True, {}),
        (np.array([0.1, 0.0]), 50.0, {"include_depot": True}),
        (np.array([0.0]), 50.0, {"include_depot": True}),
    ],
)
def test_demand_normalization_rejects_invalid_inputs(demands, capacity, extra):
    with pytest.raises(ValueError):
        normalize_demands(demands, capacity, **extra)


def test_demands_cannot_be_normalized_twice_and_tag_retains_provenance():
    raw = np.array([5.0, 10.0, 15.0])
    normalized = normalize_demands(raw, 50.0)
    with pytest.raises(ValueError, match="already normalized"):
        normalize_demands(normalized, 50.0)
    raw[0] = 999.0
    assert np.allclose(normalized.raw_demands, [5.0, 10.0, 15.0])
    assert np.allclose(normalized, [0.1, 0.2, 0.3])


def test_cvrp100_adapter_dimensions_and_original_inputs_are_preserved():
    coords, demands, capacity = random_instance(seed=17, num_customers=100)
    coords_before = coords.copy()
    demands_before = demands.copy()
    cost_matrix = pairwise(coords)
    cost_before = cost_matrix.copy()

    adapted = prepare_cvrp_input(coords, demands, capacity, DEVICE)

    assert isinstance(adapted, CVRPInput)
    assert set(adapted.keys()) == {"depot_xy", "node_xy", "node_demand"}
    assert adapted["depot_xy"].shape == (1, 1, 2)
    assert adapted["node_xy"].shape == (1, 100, 2)
    assert adapted["node_demand"].shape == (1, 100)
    assert adapted["depot_xy"].dtype is torch.float32
    assert adapted["node_xy"].dtype is torch.float32
    assert adapted["node_demand"].dtype is torch.float32
    assert adapted["depot_xy"].device == DEVICE
    assert adapted["node_xy"].device == DEVICE
    assert adapted["node_demand"].device == DEVICE

    expected_offset = coords.min(axis=0)
    expected_scale = np.max(coords.max(axis=0) - expected_offset)
    expected_xy = (coords - expected_offset) / expected_scale
    assert np.allclose(adapted.xy_offset, expected_offset)
    assert adapted.xy_scale == pytest.approx(expected_scale)
    assert np.allclose(adapted.normalized_coordinates, expected_xy)
    assert torch.allclose(adapted["depot_xy"][0, 0], torch.tensor(expected_xy[0], dtype=torch.float32))
    assert torch.allclose(adapted["node_xy"][0], torch.tensor(expected_xy[1:], dtype=torch.float32))
    assert torch.allclose(adapted["node_demand"][0], torch.tensor(demands / capacity, dtype=torch.float32))
    assert np.array_equal(adapted.customer_demands, demands)
    assert adapted.capacity == capacity
    assert adapted.include_depot is False

    # Geometry, demand and cost data are not overwritten by normalization.
    assert np.array_equal(coords, coords_before)
    assert np.array_equal(demands, demands_before)
    assert np.array_equal(cost_matrix, cost_before)
    assert np.array_equal(adapted.coordinates, coords)


def test_adapter_depot_customer_split_with_depot_included_negative_coords():
    coords = np.array(
        [[-10.0, 4.0], [2.0, -3.0], [-1.5, 8.0], [5.0, 1.0], [-6.0, -2.0]]
    )
    customer_demands = np.array([5.0, 10.0, 15.0, 20.0])
    demands_with_depot = np.concatenate(([0.0], customer_demands))

    from_customers = prepare_cvrp_input(coords, customer_demands, 50.0, DEVICE)
    from_depot = prepare_cvrp_input(
        coords, demands_with_depot, 50.0, DEVICE, include_depot=True
    )

    for key in ("depot_xy", "node_xy", "node_demand"):
        assert torch.equal(from_customers[key], from_depot[key])
    assert from_depot.include_depot is True
    assert np.array_equal(from_depot.customer_demands, customer_demands)
    assert from_depot["node_xy"].shape == (1, 4, 2)
    assert from_depot["node_demand"].shape == (1, 4)
    assert not torch.allclose(from_depot["depot_xy"], torch.zeros_like(from_depot["depot_xy"]))

    with pytest.raises(ValueError, match="depot demand must be zero"):
        prepare_cvrp_input(coords, np.array([1.0, 0.0, 5.0, 10.0, 15.0]), 50.0, DEVICE, include_depot=True)
    with pytest.raises(ValueError):
        prepare_cvrp_input(coords, customer_demands[:-1], 50.0, DEVICE, include_depot=True)
    with pytest.raises(ValueError):
        prepare_cvrp_input(coords, demands_with_depot, 50.0, DEVICE, include_depot=False)


def test_adapter_reuses_tagged_normalized_demands_without_repeating_division():
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    raw = np.array([5.0, 10.0])
    tagged = normalize_demands(raw, 50.0)

    adapted = prepare_cvrp_input(coords, tagged, 50.0, DEVICE)
    assert np.allclose(adapted["node_demand"].numpy(), [0.1, 0.2])
    assert np.array_equal(adapted.customer_demands, raw)
    assert adapted.include_depot is False

    with pytest.raises(ValueError):
        prepare_cvrp_input(coords, tagged, 100.0, DEVICE)
    with pytest.raises(ValueError):
        prepare_cvrp_input(coords, tagged, 50.0, DEVICE, include_depot=True)


def test_adapter_accepts_device_and_rejects_invalid_device():
    coords = np.array([[0.0, 0.0], [1.0, 0.0]])
    demands = np.array([1.0])
    adapted = prepare_cvrp_input(coords, demands, 10.0, "cpu")
    assert isinstance(adapted.device, torch.device)
    assert adapted.device == torch.device("cpu")
    assert adapted.validation_data is adapted
    assert adapted.degenerate is False
    with pytest.raises(ValueError):
        prepare_cvrp_input(coords, demands, 10.0, "not-a-device")
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA"):
            prepare_cvrp_input(coords, demands, 10.0, "cuda")


# ---------------------------------------------------------------------------
# Official L2R-CVRP environment and model verification
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def official():
    assert CHECKPOINT.is_file(), f"missing L2R checkpoint: {CHECKPOINT}"
    module = _load_l2r_inference(L2R_ROOT)
    solver = module.L2RSolver(CHECKPOINT, device=DEVICE)
    return SimpleNamespace(module=module, solver=solver)


def make_official_env(official, *, lower_neighbors_num=50, reduction_percentage=0.1):
    return official.module.CVRPEnv(
        problem="cvrp",
        lower_neighbors_num=lower_neighbors_num,
        reduction_percentage=reduction_percentage,
        distribution="uniform",
        device=DEVICE,
    )


def prepare_rollout(
    official,
    validation_data,
    *,
    problem_size,
    batch_size=1,
    lower_neighbors_num=50,
    reduction_percentage=0.1,
):
    env = make_official_env(
        official,
        lower_neighbors_num=lower_neighbors_num,
        reduction_percentage=reduction_percentage,
    )
    env.load_problems(
        batch_size=batch_size,
        problem_size=problem_size,
        validation_data=validation_data,
        device=DEVICE,
    )
    reset_state, _, _ = env.reset()
    upper = official.solver.upper_model
    lower = official.solver.lower_model
    upper.eval()
    lower.eval()
    upper.set_decoder_method("greedy")
    lower.set_decoder_method("greedy")
    upper.pre_forward(reset_state=reset_state)
    return env, reset_state, upper, lower


def take_depot(env):
    state, _, done = env.pre_step()
    state, _, done = env.step(torch.zeros(env.batch_size, dtype=torch.long, device=DEVICE))
    return state, bool(done)


def advance_upper_to_lower(env, upper):
    state = env.get_upper_input()
    with torch.no_grad():
        upper_scores, _, _ = upper(state)
    env.update_cur_scores(upper_scores)
    return env.get_lower_transformed_neighbors()


def test_prepared_input_passes_official_cvrp_env_validation_data(official):
    coords, demands, capacity = random_instance(seed=19, num_customers=100)
    adapted = prepare_cvrp_input(coords, demands, capacity, DEVICE)
    env = make_official_env(official)
    env.load_problems(
        batch_size=1,
        problem_size=100,
        validation_data=adapted,
        device=DEVICE,
    )

    assert env.batch_size == 1
    assert env.problem_size == 100
    assert env.depot_node_xy.shape == (1, 101, 2)
    assert env.depot_node_demand.shape == (1, 101)
    assert torch.equal(env.depot_node_xy[:, :1], adapted["depot_xy"])
    assert torch.equal(env.depot_node_xy[:, 1:], adapted["node_xy"])
    assert torch.equal(env.depot_node_demand[:, 1:], adapted["node_demand"])
    assert torch.count_nonzero(env.depot_node_demand[:, 0]) == 0
    assert env.reset_state.node_xy.shape == (1, 100, 2)
    assert env.reset_state.node_demand.shape == (1, 100)


def test_upper_embedding_and_projection_shape_trace_with_real_checkpoint(official):
    coords, demands, capacity = random_instance(seed=23, num_customers=100)
    adapted = prepare_cvrp_input(coords, demands, capacity, DEVICE)
    env, reset_state, upper, lower = prepare_rollout(
        official,
        adapted,
        problem_size=100,
        lower_neighbors_num=20,
        reduction_percentage=0.1,
    )
    captured = {}

    def capture(name):
        def hook(module, args, output):
            captured[name] = {
                "input_shape": tuple(args[0].shape),
                "output_shape": tuple(output.shape),
                "input": args[0].detach().clone(),
            }
        return hook

    embedding_handle = upper.embedding.register_forward_hook(capture("embedding"))
    project_handle = upper.Wq_last.register_forward_hook(capture("Wq_last"))
    try:
        with torch.no_grad():
            upper.pre_forward(reset_state=reset_state)
            take_depot(env)
            state = env.get_upper_input()
            upper_scores, true_selected, selected_score = upper(state)
            cached_k = upper.k.detach().clone()
            cached_v = upper.v.detach().clone()
    finally:
        embedding_handle.remove()
        project_handle.remove()

    assert captured["embedding"]["input_shape"] == (1, 101, 3)
    assert captured["embedding"]["output_shape"] == (1, 101, 128)
    assert tuple(upper.encoded_nodes.shape) == (1, 101, 128)
    assert tuple(cached_k.shape) == (1, 101, 128)
    assert tuple(cached_v.shape) == (1, 101, 128)
    assert captured["Wq_last"]["input_shape"] == (1, 1, 129)
    assert captured["Wq_last"]["output_shape"] == (1, 1, 128)
    assert tuple(upper_scores.shape) == (1, 101)
    assert tuple(true_selected.shape) == (1,)
    # Official select_next_node(..., decoding_strategy="greedy") returns
    # None for the probability/score second output.
    assert selected_score is None

    # Global feature concatenation: Depot (x, y, 0) followed by customers
    # (x, y, capacity-normalized demand).
    expected_features = torch.cat(
        (
            torch.cat((adapted["depot_xy"], torch.zeros((1, 1, 1))), dim=2),
            torch.cat((adapted["node_xy"], adapted["node_demand"][:, :, None]), dim=2),
        ),
        dim=1,
    )
    assert torch.allclose(captured["embedding"]["input"], expected_features)
    assert torch.all(captured["embedding"]["input"][0, 0, 2] == 0)
    assert torch.isfinite(captured["embedding"]["input"]).all()
    assert torch.isfinite(cached_k).all() and torch.isfinite(cached_v).all()


def test_lower_embedding_shape_and_depot_current_candidate_organization(official):
    coords, demands, capacity = random_instance(seed=29, num_customers=100)
    adapted = prepare_cvrp_input(coords, demands, capacity, DEVICE)
    env, reset_state, upper, lower = prepare_rollout(
        official,
        adapted,
        problem_size=100,
        lower_neighbors_num=20,
        reduction_percentage=0.1,
    )
    take_depot(env)
    lower_state = advance_upper_to_lower(env, upper)
    captured = {}

    def capture(name):
        def hook(module, args, output):
            captured[name] = {
                "input_shape": tuple(args[0].shape),
                "output_shape": tuple(output.shape),
                "input": args[0].detach().clone(),
            }
        return hook

    handles = [
        lower.embedding.register_forward_hook(capture("embedding")),
        lower.W_load.register_forward_hook(capture("W_load")),
        lower.W_demand.register_forward_hook(capture("W_demand")),
    ]
    try:
        with torch.no_grad():
            selected, prob = lower(lower_state)
    finally:
        for handle in handles:
            handle.remove()

    k = int(lower_state.neighbors_num_list.item())
    assert k == 20
    assert tuple(lower_state.lower_xy.shape) == (1, 22, 2)
    assert tuple(lower_state.lower_demand.shape) == (1, 20, 1)
    assert tuple(lower_state.lower_pairwise_dist.shape) == (1, 22, 22)
    assert tuple(lower_state.lower_cur_ninf_mask.shape) == (1, 1, 22)
    assert tuple(lower_state.neighbors_num_list.shape) == (1,)
    assert tuple(selected.shape) == (1,)
    # The official greedy decoder returns (selected, None).
    assert prob is None

    assert captured["embedding"]["input_shape"] == (1, 22, 2)
    assert captured["embedding"]["output_shape"] == (1, 22, 128)
    assert captured["W_load"]["input_shape"] == (1, 1, 1)
    assert captured["W_load"]["output_shape"] == (1, 1, 128)
    assert captured["W_demand"]["input_shape"] == (1, 20, 1)
    assert captured["W_demand"]["output_shape"] == (1, 20, 128)

    # Token 0 is the first (Depot) context, token 1 is the current node,
    # tokens 2.. are the candidates in lower_neighbors_index order.
    current_xy = env.depot_node_xy.gather(
        dim=1,
        index=env.current_node[:, None, None].expand(-1, 1, 2),
    )
    candidate_xy = env.depot_node_xy.gather(
        dim=1,
        index=lower_state.lower_neighbors_index.unsqueeze(-1).expand(-1, -1, 2),
    )
    raw_tokens = torch.cat((reset_state.depot_xy, current_xy, candidate_xy), dim=1)
    expected_tokens = env.data_transform(raw_tokens)
    assert torch.allclose(lower_state.lower_xy, expected_tokens)
    assert lower_state.lower_neighbors_index.shape == (1, k)
    assert torch.all(lower_state.lower_neighbors_index >= 0)
    assert torch.all(lower_state.lower_xy >= 0.0) and torch.all(lower_state.lower_xy <= 1.0)
    assert torch.allclose(
        lower_state.lower_pairwise_dist,
        torch.cdist(
            lower_state.lower_xy,
            lower_state.lower_xy,
            p=2,
            compute_mode="donot_use_mm_for_euclid_dist",
        ),
    )
    expected_demand = env.depot_node_demand.gather(
        dim=1, index=lower_state.lower_neighbors_index
    ).unsqueeze(-1)
    assert torch.allclose(lower_state.lower_demand, expected_demand)
    assert torch.count_nonzero(lower_state.lower_cur_ninf_mask[..., :2]) == 0
    assert torch.equal(
        lower_state.lower_cur_ninf_mask[..., 2:].squeeze(1) >= 0,
        lower_state.lower_neighbors_index >= 0,
    )


def test_local_normalization_excludes_first_token_from_range_and_clips_it(official):
    env = make_official_env(official)
    # Tokens: [first/depot context, current, neighbor, neighbor, neighbor].
    tokens = torch.tensor(
        [[[10.0, 10.0], [1.0, 2.0], [2.0, 4.0], [1.5, 3.0], [2.0, 2.0]]],
        dtype=torch.float32,
    )
    transformed = env.data_transform(tokens)
    # Range is computed from tokens[1:] only: min=(1,2), max=(2,4),
    # uniform ratio=max(1,2)=2.  The Depot context is outside that box and
    # is clipped to (1,1).
    expected = torch.tensor(
        [[[1.0, 1.0], [0.0, 0.0], [0.5, 1.0], [0.25, 0.5], [0.5, 0.0]]],
        dtype=torch.float32,
    )
    assert torch.allclose(transformed, expected)
    assert transformed.min() == 0.0 and transformed.max() == 1.0


def test_depot_context_token_and_depot_candidate_action_are_distinct(official):
    coords = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    demands = np.array([5.0, 5.0, 5.0, 5.0])
    adapted = prepare_cvrp_input(coords, demands, 50.0, DEVICE)
    env, reset_state, upper, lower = prepare_rollout(
        official,
        adapted,
        problem_size=4,
        lower_neighbors_num=50,
        reduction_percentage=0.0,
    )
    take_depot(env)
    state_after_depot = advance_upper_to_lower(env, upper)
    # At the Depot the Depot itself is masked; all four customers are candidates.
    assert 0 not in state_after_depot.lower_neighbors_index[0].tolist()
    first_customer = int(state_after_depot.lower_neighbors_index[0, 0].item())
    assert first_customer > 0
    env.step(torch.tensor([first_customer], dtype=torch.long, device=DEVICE))
    state_after_customer = advance_upper_to_lower(env, upper)

    candidates = state_after_customer.lower_neighbors_index[0].tolist()
    assert 0 in candidates, "after leaving the depot it must be a selectable return action"
    depot_column = candidates.index(0)
    assert int(state_after_customer.lower_neighbors_index[0, depot_column]) == 0
    # Token 0 remains the initial Depot context, token 1 is the current customer.
    assert not torch.allclose(
        state_after_customer.lower_xy[:, 0], state_after_customer.lower_xy[:, 1]
    )
    assert torch.allclose(
        env.depot_node_demand[:, 0],
        torch.zeros_like(env.depot_node_demand[:, 0]),
    )
    assert torch.equal(
        state_after_customer.lower_demand[0, depot_column],
        torch.tensor([0.0]),
    )
    assert state_after_customer.lower_cur_ninf_mask[0, 0, 2 + depot_column] == 0.0
    assert torch.all(torch.isfinite(state_after_customer.lower_xy))
    assert depot_column < state_after_customer.lower_neighbors_index.shape[1]


def test_dynamic_load_changes_lower_relative_demand(official):
    coords = np.array(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 1.0], [3.0, 0.0], [2.0, -1.0], [4.0, 1.0], [5.0, 0.0], [6.0, -1.0]]
    )
    demands = np.array([5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0])
    adapted = prepare_cvrp_input(coords, demands, 100.0, DEVICE)
    env, reset_state, upper, lower = prepare_rollout(
        official,
        adapted,
        problem_size=7,
        lower_neighbors_num=50,
        reduction_percentage=0.0,
    )
    take_depot(env)
    state1 = advance_upper_to_lower(env, upper)
    captured = []

    def capture_demand(module, args, output):
        captured.append(args[0].detach().clone())

    handle = lower.W_demand.register_forward_hook(capture_demand)
    try:
        with torch.no_grad():
            lower(state1)
    finally:
        handle.remove()
    relative1 = captured[-1]
    expected1 = torch.clip(state1.lower_demand / 1.0, 0.0, 1.0)
    assert torch.allclose(relative1, expected1)

    # Select customer 1 (normalized demand 0.05), leaving load = 0.95.
    candidates1 = state1.lower_neighbors_index[0].tolist()
    assert 1 in candidates1
    env.step(torch.tensor([1], dtype=torch.long, device=DEVICE))
    state2 = advance_upper_to_lower(env, upper)
    assert env.load.item() == pytest.approx(0.95)
    handle = lower.W_demand.register_forward_hook(capture_demand)
    try:
        with torch.no_grad():
            lower(state2)
    finally:
        handle.remove()
    relative2 = captured[-1]
    load_tensor = state2.load[:, None, None]
    expected2 = torch.clip(state2.lower_demand / load_tensor, 0.0, 1.0)
    assert torch.allclose(relative2, expected2)
    # The same candidate's relative demand has increased because Load fell.
    candidates2 = state2.lower_neighbors_index[0].tolist()
    shared = set(candidates1) & set(candidates2) - {0}
    assert shared
    node = sorted(shared)[0]
    col1 = candidates1.index(node)
    col2 = candidates2.index(node)
    assert relative2[0, col2, 0] > relative1[0, col1, 0]
    expected = torch.clip(state2.lower_demand[0, col2] / state2.load[0], 0.0, 1.0)
    assert torch.allclose(relative2[0, col2, 0], expected)


def test_lower_zero_load_uses_ones_guard_and_produces_finite_values(official):
    coords, demands, capacity = random_instance(seed=31, num_customers=7, low=-2.0, high=3.0)
    adapted = prepare_cvrp_input(coords, demands, capacity, DEVICE)
    env, reset_state, upper, lower = prepare_rollout(
        official,
        adapted,
        problem_size=7,
        lower_neighbors_num=50,
        reduction_percentage=0.0,
    )
    take_depot(env)
    state = advance_upper_to_lower(env, upper)
    zero_state = copy.copy(state)
    zero_state.load = torch.zeros_like(state.load)
    captured = {}

    def capture(name):
        def hook(module, args, output):
            captured[name] = args[0].detach().clone()
        return hook

    handles = [
        lower.W_load.register_forward_hook(capture("load")),
        lower.W_demand.register_forward_hook(capture("demand")),
    ]
    lower.set_decoder_method("sampling")
    try:
        with torch.no_grad():
            selected, prob = lower(zero_state)
    finally:
        lower.set_decoder_method("greedy")
        for handle in handles:
            handle.remove()

    assert torch.equal(captured["load"], torch.ones_like(captured["load"]))
    assert torch.allclose(
        captured["demand"],
        torch.clip(zero_state.lower_demand, 0.0, 1.0),
    )
    # Sampling exposes the selected-node probability, which must be finite
    # even though the Load guard replaced zero by one.
    assert prob is not None and torch.isfinite(prob).all()
    assert tuple(selected.shape) == (1,)


def test_batch_padding_and_mask_are_consistent_in_official_environment(official):
    coords = np.array(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 1.0], [3.0, 0.0], [2.5, -1.0], [4.0, 1.0], [5.0, 0.0], [6.0, 0.0]]
    )
    demands_a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    demands_b = np.array([1.0, 95.0, 20.0, 4.0, 30.0, 2.0, 1.0])
    adapted_a = prepare_cvrp_input(coords, demands_a, 100.0, DEVICE)
    adapted_b = prepare_cvrp_input(coords, demands_b, 100.0, DEVICE)
    validation = {
        key: torch.cat((adapted_a[key], adapted_b[key]), dim=0)
        for key in ("depot_xy", "node_xy", "node_demand")
    }
    env = make_official_env(official, lower_neighbors_num=50, reduction_percentage=0.0)
    env.load_problems(
        batch_size=2,
        problem_size=7,
        validation_data=validation,
        device=DEVICE,
    )
    reset_state, _, _ = env.reset()
    upper = official.solver.upper_model
    lower = official.solver.lower_model
    upper.eval()
    lower.eval()
    upper.set_decoder_method("greedy")
    lower.set_decoder_method("greedy")
    upper.pre_forward(reset_state=reset_state)
    take_depot(env)
    advance_upper_to_lower(env, upper)

    # A leaves depot and visits customer 1 (load 0.99); B visits customer 2
    # (load 0.05), after which only four of its remaining customers fit.
    env.step(torch.tensor([1, 2], dtype=torch.long, device=DEVICE))
    with torch.no_grad():
        upper_state = env.get_upper_input()
        upper_scores, _, _ = upper(upper_state)
    env.update_cur_scores(upper_scores)
    state = env.get_lower_transformed_neighbors()
    counts = state.neighbors_num_list
    assert counts.tolist() == [7, 5]
    assert tuple(state.lower_xy.shape) == (2, 9, 2)
    assert tuple(state.lower_demand.shape) == (2, 7, 1)
    assert tuple(state.lower_pairwise_dist.shape) == (2, 9, 9)
    # Row 1 has two padding slots at candidate columns 5 and 6.
    assert torch.equal(state.lower_demand[1, 5:, 0], torch.zeros(2))
    assert torch.all(state.lower_cur_ninf_mask[1, 0, 2 + 5:] == float("-inf"))
    assert torch.equal(state.lower_neighbors_index[1, 5:], torch.full((2,), 2))
    # Padding coordinates were replaced with the current-node coordinates
    # before local normalization; they equal the transformed current token.
    assert torch.allclose(state.lower_xy[1, 2 + 5:, :], state.lower_xy[1, 1:2, :].expand(2, 2))
    valid_counts = (state.lower_cur_ninf_mask[..., 2:] >= 0).sum(dim=-1).squeeze(1)
    assert torch.equal(valid_counts, counts)
    captured = {}

    def hook(module, args, output):
        captured["input"] = tuple(args[0].shape)
        captured["output"] = tuple(output.shape)

    handle = lower.embedding.register_forward_hook(hook)
    try:
        with torch.no_grad():
            selected, prob = lower(state)
    finally:
        handle.remove()
    assert captured["input"] == (2, 9, 2)
    assert captured["output"] == (2, 9, 128)
    assert tuple(selected.shape) == (2,)
    assert prob is None
    # A valid action is not the current (already visited) node; padding uses
    # the current-node index for B, so a padding selection would equal 2.
    assert int(selected[0].item()) != 1
    assert int(selected[1].item()) != 2
    assert torch.equal(
        env.visited_ninf_flag[torch.arange(2), selected] == 0,
        torch.ones(2, dtype=torch.bool),
    )
