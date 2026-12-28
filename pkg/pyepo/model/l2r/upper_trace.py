"""Default-off debugging trace for the official L2R CVRP upper model.

The official ``CVRPUpperModel`` and ``Model_Lib`` functions are not replaced or
rewritten.  :class:`UpperTraceSession` temporarily installs forward hooks on
``embedding``/``Wq_last`` and wraps the two module-level functions used by the
upper forward (``adaptation_attention_free_module`` and ``compatibility``) while
delegating to the original implementations.  The wrappers only record detached
tensor copies; they return the original output unchanged.

The high-level solver wrapper in :mod:`pyepo.model.l2r.cvrp_trace` constructs
this session only when tracing is explicitly enabled.  The ordinary inference
path never imports or installs these hooks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Small tensor helpers
# ---------------------------------------------------------------------------


def _cpu_clone(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu").clone()
    return value


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0 or b.numel() == 0:
        return 0.0
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return float("nan")
    return float((a.to(torch.float64) - b.to(torch.float64)).abs().max().item())


def _shape_map(mapping: Dict[str, Any]) -> Dict[str, Tuple[int, ...]]:
    result: Dict[str, Tuple[int, ...]] = {}
    for name, value in mapping.items():
        if isinstance(value, torch.Tensor):
            result[name] = tuple(int(size) for size in value.shape)
    return result


# ---------------------------------------------------------------------------
# Independent mathematical references
# ---------------------------------------------------------------------------


@dataclass
class AAFMReference:
    """Stable per-feature softmax reference for AAFM.

    Official AAFM computes, for each feature dimension ``d``::

        w_jd = softmax_j(attention_bias_j + k_jd)
        context_d = sigmoid(q_d) * sum_j w_jd * v_jd

    The reference forms ``softmax`` in float64 to avoid the elementwise
    ``exp(k)`` scaling used by the official implementation.  It is used only
    for verification and is never substituted for the official function.
    """

    sigmoid_query: torch.Tensor
    effective_bias: torch.Tensor
    weights: torch.Tensor
    weighted_value: torch.Tensor
    context: torch.Tensor


def _prepare_mask(
    adaptation_bias: torch.Tensor, ninf_mask: Optional[torch.Tensor]
) -> torch.Tensor:
    if ninf_mask is None:
        return adaptation_bias
    return adaptation_bias + ninf_mask


def aafm_stable_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    adaptation_bias: torch.Tensor,
    ninf_mask: Optional[torch.Tensor] = None,
) -> AAFMReference:
    """Compute AAFM via a numerically stable per-dimension softmax (float64)."""

    with torch.no_grad():
        q64 = q.to(torch.float64)
        k64 = k.to(torch.float64)
        v64 = v.to(torch.float64)
        effective = _prepare_mask(adaptation_bias, ninf_mask).to(torch.float64)

        # q: (B, n, D), k/v: (B, m, D), effective: (B, n, m)
        logits = effective.unsqueeze(-1) + k64.unsqueeze(1)  # (B, n, m, D)
        valid_any = (~torch.isneginf(effective)).any(dim=-1, keepdim=True)  # (B,n,1)
        weights = torch.softmax(logits, dim=2)
        # All-masked query rows are outside normal upper inference; keep the
        # reference finite there rather than inventing weights.
        weights = torch.where(valid_any.unsqueeze(-1), weights, torch.zeros_like(weights))
        weighted_value = torch.sum(weights * v64.unsqueeze(1), dim=2)
        context = torch.sigmoid(q64) * weighted_value
        return AAFMReference(
            sigmoid_query=torch.sigmoid(q64),
            effective_bias=effective,
            weights=weights,
            weighted_value=weighted_value,
            context=context,
        )


@dataclass
class AAFMStatistics:
    """Intermediates of the official exponential-weighted AAFM formula."""

    sigmoid_query: torch.Tensor
    effective_bias: torch.Tensor
    numerator: torch.Tensor
    denominator: torch.Tensor
    weighted_value: torch.Tensor
    context: torch.Tensor
    finite: bool


def aafm_official_statistics(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    adaptation_bias: torch.Tensor,
    ninf_mask: Optional[torch.Tensor] = None,
) -> AAFMStatistics:
    """Reproduce the official AAFM intermediates on captured inputs.

    This uses exactly the operations in ``Model_Lib.adaptation_attention_free_module``
    so the trace can expose its numerator, denominator and per-dimension
    aggregation.  The actual captured forward output is stored separately as
    ``AAFMRecord.context``.
    """

    with torch.no_grad():
        sigmoid_q = torch.sigmoid(q)
        effective = _prepare_mask(adaptation_bias, ninf_mask)
        exp_bias = torch.exp(effective)
        exp_k = torch.exp(k)
        numerator = exp_bias @ (exp_k * v)
        denominator = exp_bias @ exp_k
        weighted = numerator / denominator
        context = sigmoid_q * weighted
        finite = bool(
            torch.isfinite(numerator).all()
            and torch.isfinite(denominator).all()
            and torch.isfinite(weighted).all()
            and torch.isfinite(context).all()
        )
        return AAFMStatistics(
            sigmoid_query=sigmoid_q,
            effective_bias=effective,
            numerator=numerator,
            denominator=denominator,
            weighted_value=weighted,
            context=context,
            finite=finite,
        )


@dataclass
class CompatibilityReference:
    """Intermediates of ``Model_Lib.compatibility``."""

    dot_product: torch.Tensor
    scaled_score: torch.Tensor
    logits_before_tanh: torch.Tensor
    logits_after_tanh: torch.Tensor
    masked_logits: torch.Tensor
    probabilities: torch.Tensor


def compatibility_reference(
    q_out: torch.Tensor,
    nodes_embedded: torch.Tensor,
    cur_bias: torch.Tensor,
    ninf_mask: torch.Tensor,
    *,
    sqrt_embedding_dim: float,
    logit_clipping: float,
) -> CompatibilityReference:
    """Reproduce the official compatibility calculation from its inputs."""

    with torch.no_grad():
        dot_product = torch.matmul(q_out, nodes_embedded.transpose(1, 2))
        scaled_score = dot_product / sqrt_embedding_dim
        logits_before_tanh = scaled_score + cur_bias
        logits_after_tanh = logit_clipping * torch.tanh(logits_before_tanh)
        masked_logits = logits_after_tanh + ninf_mask
        probabilities = F.softmax(masked_logits, dim=-1)
        return CompatibilityReference(
            dot_product=dot_product,
            scaled_score=scaled_score,
            logits_before_tanh=logits_before_tanh,
            logits_after_tanh=logits_after_tanh,
            masked_logits=masked_logits,
            probabilities=probabilities,
        )


# ---------------------------------------------------------------------------
# Trace records
# ---------------------------------------------------------------------------


@dataclass
class AAFMRecord:
    log_scale: float
    alpha_attn: float
    query: torch.Tensor  # (B, n, D)
    key: torch.Tensor  # (B, m, D) candidate K
    value: torch.Tensor  # (B, m, D) candidate V
    adaptation_bias: torch.Tensor  # pre-mask attention distance bias (B,n,m)
    ninf_mask: torch.Tensor  # mask actually added (B,n,m); zeros when None
    has_mask: bool
    effective_bias: torch.Tensor
    sigmoid_query: torch.Tensor
    numerator: torch.Tensor
    denominator: torch.Tensor
    weighted_value: torch.Tensor
    context: torch.Tensor  # actual output returned by the official AAFM
    stable_context: torch.Tensor  # float64 stable-softmax reference
    official_formula_max_abs_error: float
    stable_reference_max_abs_error: float
    finite: bool
    shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)

    def shape_trace(self) -> Dict[str, Tuple[int, ...]]:
        return dict(self.shapes)


@dataclass
class CompatibilityRecord:
    context: torch.Tensor  # AAFM context / q_out passed to compatibility
    candidate_embeddings: torch.Tensor  # original node embeddings, (B,m,D)
    candidate_indices: torch.Tensor  # global node indices, (B,m)
    sqrt_embedding_dim: float
    alpha_com: float
    log_scale: float
    logit_clipping: float
    dot_product: torch.Tensor
    scaled_score: torch.Tensor
    compatibility_bias: torch.Tensor  # cur_bias, already includes -log_scale*alpha_com
    logits_before_tanh: torch.Tensor
    logits_after_tanh: torch.Tensor
    mask: torch.Tensor
    masked_logits: torch.Tensor
    probabilities: torch.Tensor  # actual returned softmax probs (B,m)
    recomputed_probabilities: torch.Tensor
    probability_sums: torch.Tensor
    global_scores: Optional[torch.Tensor]  # scattered back to (B, N+1)
    max_recompute_error: float
    finite: bool
    shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)

    def shape_trace(self) -> Dict[str, Tuple[int, ...]]:
        return dict(self.shapes)


@dataclass
class UpperStaticTrace:
    """Values computed once per instance by ``CVRPUpperModel.pre_forward``."""

    global_features: torch.Tensor  # embedding input (B, N+1, 3)
    global_embedding: torch.Tensor  # H (B, N+1, D)
    cached_k: torch.Tensor  # (B, N+1, D)
    cached_v: torch.Tensor  # (B, N+1, D)
    single_head_key: torch.Tensor  # original embedding used by compatibility
    log_scale: float
    alpha_attn: float
    alpha_com: float
    embedding_call_count: int
    pre_forward_call_count: int
    data_ptrs: Dict[str, int]
    shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)

    def shape_trace(self) -> Dict[str, Tuple[int, ...]]:
        return dict(self.shapes)


@dataclass
class UpperStepTrace:
    step_index: int
    selected_count: int
    current_node: torch.Tensor  # (B,) CPU long
    load: torch.Tensor  # (B,) CPU float
    problem_size: int
    batch_size: int
    query_input: torch.Tensor  # (B, 1, D+1) Wq_last input
    query: torch.Tensor  # (B, 1, D) Wq_last output
    current_embedding: torch.Tensor  # (B, 1, D) encoded current node
    candidate_indices: torch.Tensor  # (B, m) upper_unvisited_index
    candidate_distances: torch.Tensor  # (B, 1, m) upper_cur_dist
    candidate_mask: torch.Tensor  # (B, 1, m) upper_cur_ninf_mask
    candidate_k: torch.Tensor  # (B, m, D)
    candidate_v: torch.Tensor  # (B, m, D)
    candidate_embeddings: torch.Tensor  # (B, m, D) original node embedding
    attention: AAFMRecord
    compatibility: CompatibilityRecord
    upper_scores: torch.Tensor  # (B, N+1) global upper scores
    true_selected: torch.Tensor  # (B,) selected global node
    selected_score: Any  # None for greedy
    static_cache_unchanged: Dict[str, bool]
    static_cache_identity: Dict[str, bool]
    shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)

    def shape_trace(self) -> Dict[str, Tuple[int, ...]]:
        result = dict(self.shapes)
        result.update({f"aafm.{k}": v for k, v in self.attention.shape_trace().items()})
        result.update(
            {f"compatibility.{k}": v for k, v in self.compatibility.shape_trace().items()}
        )
        return result


@dataclass
class UpperTraceRun:
    static: Optional[UpperStaticTrace]
    steps: List[UpperStepTrace]
    alpha_attn: Optional[float] = None
    alpha_com: Optional[float] = None


# ---------------------------------------------------------------------------
# Temporary tracing session
# ---------------------------------------------------------------------------


@dataclass
class _PartialStep:
    step_index: int
    selected_count: int
    current_node: torch.Tensor
    load: torch.Tensor
    problem_size: int
    batch_size: int
    candidate_indices: torch.Tensor
    candidate_distances: torch.Tensor
    candidate_mask: torch.Tensor
    static_cache_unchanged: Dict[str, bool]
    static_cache_identity: Dict[str, bool]
    query_input: Optional[torch.Tensor] = None
    query: Optional[torch.Tensor] = None
    attention: Optional[AAFMRecord] = None
    compatibility: Optional[CompatibilityRecord] = None
    upper_scores: Optional[torch.Tensor] = None
    true_selected: Optional[torch.Tensor] = None
    selected_score: Any = None


@dataclass
class _RunState:
    static: Optional[UpperStaticTrace] = None
    steps: List[UpperStepTrace] = field(default_factory=list)
    static_snapshot: Optional[Dict[str, torch.Tensor]] = None
    static_ptrs: Optional[Dict[str, int]] = None
    embedding_calls: List[Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=list)


class UpperTraceSession:
    """Record detailed Upper Model internals without changing its outputs.

    Parameters
    ----------
    upper_model:
        The official ``CVRPUpperModel`` instance to observe.
    enabled:
        If ``False``, entering the context installs nothing and returns the
        model unchanged.  The high-level ``CVRPTracer`` defaults to disabled.
    record_steps:
        Optional iterable of zero-based upper-forward indices.  If ``None``,
        every upper forward call is recorded.
    """

    def __init__(
        self,
        upper_model: torch.nn.Module,
        *,
        enabled: bool = True,
        record_steps: Optional[Sequence[int]] = None,
    ) -> None:
        self.upper_model = upper_model
        self.enabled = bool(enabled)
        self.record_steps = (
            None if record_steps is None else frozenset(int(i) for i in record_steps)
        )
        self.runs: List[UpperTraceRun] = []

        self._installed = False
        self._hooks: List[Any] = []
        self._globals: Dict[str, Any] = {}
        self._orig_globals: Dict[str, Any] = {}
        self._had_instance_pre_forward = False
        self._orig_instance_pre_forward: Any = None
        self._run_state: Optional[_RunState] = None
        self._active_run: Optional[UpperTraceRun] = None
        self._current_step: Optional[_PartialStep] = None
        self._current_step_index: Optional[int] = None
        self._step_counter = 0
        self._upper_active = False

    # -- public properties -------------------------------------------------
    @property
    def run(self) -> Optional[UpperTraceRun]:
        return self._active_run

    @property
    def steps(self) -> List[UpperStepTrace]:
        return [] if self._active_run is None else self._active_run.steps

    # -- context manager ---------------------------------------------------
    def __enter__(self) -> "UpperTraceSession":
        if not self.enabled:
            return self
        if self._installed:
            raise RuntimeError("UpperTraceSession is already installed")
        self._install()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._installed:
            self._uninstall()
        self._upper_active = False
        self._current_step = None
        self._current_step_index = None

    def _install(self) -> None:
        model = self.upper_model
        self._install_hooks()
        self._install_pre_forward_wrapper()
        self._install_function_wrappers()
        self._installed = True

    def _uninstall(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()

        model = self.upper_model
        try:
            if self._had_instance_pre_forward:
                setattr(model, "pre_forward", self._orig_instance_pre_forward)
            elif "pre_forward" in model.__dict__:
                delattr(model, "pre_forward")
        finally:
            for name, original in self._orig_globals.items():
                self._globals[name] = original
            self._orig_globals.clear()
            self._installed = False

    def _install_hooks(self) -> None:
        model = self.upper_model
        self._hooks.append(
            model.embedding.register_forward_hook(self._embedding_hook)
        )
        self._hooks.append(
            model.Wq_last.register_forward_hook(self._wq_last_hook)
        )
        self._hooks.append(
            model.register_forward_pre_hook(self._upper_pre_hook, with_kwargs=True)
        )
        self._hooks.append(
            model.register_forward_hook(self._upper_post_hook, with_kwargs=True)
        )

    def _install_pre_forward_wrapper(self) -> None:
        model = self.upper_model
        self._had_instance_pre_forward = "pre_forward" in model.__dict__
        if self._had_instance_pre_forward:
            self._orig_instance_pre_forward = model.__dict__["pre_forward"]
        original = model.pre_forward

        def traced_pre_forward(reset_state):
            self._start_new_run()
            result = original(reset_state)
            self._capture_static(reset_state)
            return result

        model.pre_forward = traced_pre_forward

    def _install_function_wrappers(self) -> None:
        forward = type(self.upper_model).forward
        globals_dict = forward.__globals__
        self._globals = globals_dict
        needed = ("adaptation_attention_free_module", "compatibility")
        for name in needed:
            if name not in globals_dict:
                raise RuntimeError(
                    f"Upper model module does not expose {name}; cannot trace."
                )
            original = globals_dict[name]
            if getattr(original, "_l2r_trace_wrapper", False):
                raise RuntimeError("UpperTraceSession is already active for this model.")
            self._orig_globals[name] = original

        original_aafm = self._orig_globals["adaptation_attention_free_module"]
        original_compat = self._orig_globals["compatibility"]

        def aafm_wrapper(q, k, v, adaptation_bias, ninf_mask=None):
            result = original_aafm(q, k, v, adaptation_bias, ninf_mask)
            if self._upper_active and self._current_step is not None:
                self._record_aafm(q, k, v, adaptation_bias, ninf_mask, result)
            return result

        def compatibility_wrapper(
            model_params, q_out, nodes_embedded, cur_bias, ninf_mask
        ):
            result = original_compat(
                model_params, q_out, nodes_embedded, cur_bias, ninf_mask
            )
            if self._upper_active and self._current_step is not None:
                self._record_compatibility(
                    model_params, q_out, nodes_embedded, cur_bias, ninf_mask, result
                )
            return result

        aafm_wrapper._l2r_trace_wrapper = True  # type: ignore[attr-defined]
        compatibility_wrapper._l2r_trace_wrapper = True  # type: ignore[attr-defined]

        globals_dict["adaptation_attention_free_module"] = aafm_wrapper
        globals_dict["compatibility"] = compatibility_wrapper

    # -- run lifecycle -----------------------------------------------------
    def _start_new_run(self) -> None:
        self._run_state = _RunState()
        self._active_run = UpperTraceRun(
            static=None,
            steps=self._run_state.steps,
            alpha_attn=self._scalar(self.upper_model.alpha_attn),
            alpha_com=self._scalar(self.upper_model.alpha_com),
        )
        self.runs.append(self._active_run)
        self._step_counter = 0
        self._current_step = None
        self._current_step_index = None
        self._upper_active = False

    @staticmethod
    def _scalar(value: Any) -> float:
        if isinstance(value, torch.Tensor):
            return float(value.detach().to("cpu").reshape(-1)[0].item())
        return float(value)

    def _capture_static(self, reset_state: Any) -> None:
        model = self.upper_model
        if self._run_state is None or self._active_run is None:
            return
        if not self._run_state.embedding_calls:
            raise RuntimeError(
                "UpperTraceSession did not observe an embedding call during pre_forward."
            )
        features, embedding = self._run_state.embedding_calls[-1]
        encoded_nodes = model.encoded_nodes
        cached_k = model.k
        cached_v = model.v
        single_head_key = model.single_head_key
        if any(
            tensor is None
            for tensor in (encoded_nodes, cached_k, cached_v, single_head_key)
        ):
            raise RuntimeError("pre_forward did not populate encoded/K/V caches.")

        self._run_state.static_snapshot = {
            "embedding": encoded_nodes.detach().clone(),
            "k": cached_k.detach().clone(),
            "v": cached_v.detach().clone(),
            "single_head_key": single_head_key.detach().clone(),
        }
        self._run_state.static_ptrs = {
            "embedding": int(encoded_nodes.data_ptr()),
            "k": int(cached_k.data_ptr()),
            "v": int(cached_v.data_ptr()),
            "single_head_key": int(single_head_key.data_ptr()),
        }
        static = UpperStaticTrace(
            global_features=_cpu_clone(features),
            global_embedding=_cpu_clone(embedding),
            cached_k=_cpu_clone(cached_k),
            cached_v=_cpu_clone(cached_v),
            single_head_key=_cpu_clone(single_head_key),
            log_scale=self._scalar(model.log_scale),
            alpha_attn=self._scalar(model.alpha_attn),
            alpha_com=self._scalar(model.alpha_com),
            embedding_call_count=len(self._run_state.embedding_calls),
            pre_forward_call_count=1,
            data_ptrs=dict(self._run_state.static_ptrs),
            shapes=_shape_map(
                {
                    "global_features": features,
                    "global_embedding": embedding,
                    "cached_k": cached_k,
                    "cached_v": cached_v,
                    "single_head_key": single_head_key,
                }
            ),
        )
        self._active_run.static = static
        self._run_state.static = static

    # -- hooks -------------------------------------------------------------
    def _embedding_hook(self, module, inputs, output) -> None:
        if self._run_state is None:
            return
        if inputs and isinstance(inputs[0], torch.Tensor):
            self._run_state.embedding_calls.append(
                (_cpu_clone(inputs[0]), _cpu_clone(output))
            )

    def _wq_last_hook(self, module, inputs, output) -> None:
        step = self._current_step
        if step is None or not self._upper_active:
            return
        if inputs and isinstance(inputs[0], torch.Tensor):
            step.query_input = _cpu_clone(inputs[0])
        step.query = _cpu_clone(output)

    def _upper_pre_hook(self, module, args, kwargs) -> None:
        self._upper_active = False
        self._current_step = None
        self._current_step_index = None
        if self._run_state is None or self._active_run is None:
            return
        state = args[0] if args else kwargs.get("state")
        if state is None or getattr(state, "current_node", None) is None:
            # First move: official upper returns None and performs no QKV math.
            return
        index = self._step_counter
        self._step_counter += 1
        self._upper_active = True
        self._current_step_index = index
        if self.record_steps is not None and index not in self.record_steps:
            return

        changed, identity = self._check_static_cache()
        self._current_step = _PartialStep(
            step_index=index,
            selected_count=int(getattr(state, "selected_count", -1)),
            current_node=_cpu_clone(state.current_node),
            load=_cpu_clone(state.load),
            problem_size=int(getattr(state, "problem_size", -1)),
            batch_size=int(getattr(state, "batch_size", 0)),
            candidate_indices=_cpu_clone(state.upper_unvisited_index),
            candidate_distances=_cpu_clone(state.upper_cur_dist),
            candidate_mask=_cpu_clone(state.upper_cur_ninf_mask),
            static_cache_unchanged=changed,
            static_cache_identity=identity,
        )

    def _upper_post_hook(self, module, args, kwargs, output) -> None:
        partial = self._current_step
        self._upper_active = False
        self._current_step = None
        self._current_step_index = None
        if partial is None or output is None or self._active_run is None:
            return
        if output[0] is None:
            return
        partial.upper_scores = _cpu_clone(output[0])
        partial.true_selected = _cpu_clone(output[1])
        partial.selected_score = output[2]
        if partial.attention is None or partial.compatibility is None:
            raise RuntimeError(
                "Upper trace did not capture AAFM and compatibility outputs. "
                "The L2R model may have changed its implementation."
            )
        if partial.query_input is None or partial.query is None:
            raise RuntimeError("Upper trace did not capture the dynamic query.")

        compat = partial.compatibility
        compat.global_scores = _cpu_clone(partial.upper_scores)

        step = UpperStepTrace(
            step_index=partial.step_index,
            selected_count=partial.selected_count,
            current_node=partial.current_node,
            load=partial.load,
            problem_size=partial.problem_size,
            batch_size=partial.batch_size,
            query_input=partial.query_input,
            query=partial.query,
            current_embedding=partial.query_input[..., :-1].clone(),
            candidate_indices=partial.candidate_indices,
            candidate_distances=partial.candidate_distances,
            candidate_mask=partial.candidate_mask,
            candidate_k=partial.attention.key,
            candidate_v=partial.attention.value,
            candidate_embeddings=compat.candidate_embeddings,
            attention=partial.attention,
            compatibility=compat,
            upper_scores=partial.upper_scores,
            true_selected=partial.true_selected,
            selected_score=partial.selected_score,
            static_cache_unchanged=partial.static_cache_unchanged,
            static_cache_identity=partial.static_cache_identity,
        )
        step.shapes = _shape_map(
            {
                "query_input": step.query_input,
                "query": step.query,
                "current_embedding": step.current_embedding,
                "candidate_indices": step.candidate_indices,
                "candidate_distances": step.candidate_distances,
                "candidate_mask": step.candidate_mask,
                "candidate_k": step.candidate_k,
                "candidate_v": step.candidate_v,
                "candidate_embeddings": step.candidate_embeddings,
                "upper_scores": step.upper_scores,
                "true_selected": step.true_selected,
            }
        )
        self._active_run.steps.append(step)

    def _check_static_cache(self) -> Tuple[Dict[str, bool], Dict[str, bool]]:
        model = self.upper_model
        run_state = self._run_state
        changed: Dict[str, bool] = {}
        identity: Dict[str, bool] = {}
        if run_state is None or run_state.static_snapshot is None:
            return changed, identity
        current = {
            "embedding": model.encoded_nodes,
            "k": model.k,
            "v": model.v,
            "single_head_key": model.single_head_key,
        }
        for name, tensor in current.items():
            snapshot = run_state.static_snapshot[name]
            same_value = tensor is not None and tensor.shape == snapshot.shape and torch.equal(
                tensor, snapshot
            )
            changed[name] = bool(same_value)
            identity[name] = bool(
                tensor is not None
                and int(tensor.data_ptr()) == run_state.static_ptrs[name]
            )
        return changed, identity

    # -- function wrappers -------------------------------------------------
    def _record_aafm(self, q, k, v, adaptation_bias, ninf_mask, result) -> None:
        partial = self._current_step
        if partial is None:
            return
        q_c = _cpu_clone(q)
        k_c = _cpu_clone(k)
        v_c = _cpu_clone(v)
        bias_c = _cpu_clone(adaptation_bias)
        has_mask = ninf_mask is not None
        if has_mask:
            mask_c = _cpu_clone(ninf_mask)
        else:
            mask_c = torch.zeros_like(bias_c)
        out_c = _cpu_clone(result)
        log_scale = self._scalar(self.upper_model.log_scale)
        alpha_attn = self._scalar(self.upper_model.alpha_attn)

        stats = aafm_official_statistics(
            q_c, k_c, v_c, bias_c, ninf_mask=mask_c if has_mask else None
        )
        stable = aafm_stable_reference(
            q_c, k_c, v_c, bias_c, ninf_mask=mask_c if has_mask else None
        )
        formula_error = _max_abs_diff(out_c, stats.context)
        stable_error = _max_abs_diff(out_c, stable.context)

        record = AAFMRecord(
            log_scale=log_scale,
            alpha_attn=alpha_attn,
            query=q_c,
            key=k_c,
            value=v_c,
            adaptation_bias=bias_c,
            ninf_mask=mask_c,
            has_mask=has_mask,
            effective_bias=stats.effective_bias,
            sigmoid_query=stats.sigmoid_query,
            numerator=stats.numerator,
            denominator=stats.denominator,
            weighted_value=stats.weighted_value,
            context=out_c,
            stable_context=stable.context,
            official_formula_max_abs_error=formula_error,
            stable_reference_max_abs_error=stable_error,
            finite=bool(torch.isfinite(out_c).all()),
        )
        record.shapes = _shape_map(
            {
                "query": record.query,
                "key": record.key,
                "value": record.value,
                "adaptation_bias": record.adaptation_bias,
                "ninf_mask": record.ninf_mask,
                "effective_bias": record.effective_bias,
                "sigmoid_query": record.sigmoid_query,
                "numerator": record.numerator,
                "denominator": record.denominator,
                "weighted_value": record.weighted_value,
                "context": record.context,
                "stable_context": record.stable_context,
            }
        )
        partial.attention = record

    def _record_compatibility(
        self,
        model_params,
        q_out,
        nodes_embedded,
        cur_bias,
        ninf_mask,
        result,
    ) -> None:
        partial = self._current_step
        if partial is None:
            return
        q_out_c = _cpu_clone(q_out)
        nodes_c = _cpu_clone(nodes_embedded)
        bias_c = _cpu_clone(cur_bias)
        mask_c = _cpu_clone(ninf_mask)
        probs_c = _cpu_clone(result)
        sqrt_dim = float(model_params["sqrt_embedding_dim"])
        clipping = float(model_params["logit_clipping"])
        ref = compatibility_reference(
            q_out_c,
            nodes_c,
            bias_c,
            mask_c,
            sqrt_embedding_dim=sqrt_dim,
            logit_clipping=clipping,
        )
        probs_ref = ref.probabilities.squeeze(1)
        if probs_ref.shape == probs_c.shape:
            recompute_error = _max_abs_diff(probs_c, probs_ref)
        else:
            probs_ref = ref.probabilities
            recompute_error = float("nan")
        candidate_indices = partial.candidate_indices
        if candidate_indices.shape[0] >= 1:
            candidate_indices = candidate_indices.clone()

        record = CompatibilityRecord(
            context=q_out_c,
            candidate_embeddings=nodes_c,
            candidate_indices=candidate_indices,
            sqrt_embedding_dim=sqrt_dim,
            alpha_com=self._scalar(self.upper_model.alpha_com),
            log_scale=self._scalar(self.upper_model.log_scale),
            logit_clipping=clipping,
            dot_product=ref.dot_product,
            scaled_score=ref.scaled_score,
            compatibility_bias=bias_c,
            logits_before_tanh=ref.logits_before_tanh,
            logits_after_tanh=ref.logits_after_tanh,
            mask=mask_c,
            masked_logits=ref.masked_logits,
            probabilities=probs_c,
            recomputed_probabilities=probs_ref,
            probability_sums=probs_c.sum(dim=-1) if probs_c.ndim >= 2 else probs_c.clone(),
            global_scores=None,
            max_recompute_error=recompute_error,
            finite=bool(torch.isfinite(probs_c).all()),
        )
        record.shapes = _shape_map(
            {
                "context": record.context,
                "candidate_embeddings": record.candidate_embeddings,
                "candidate_indices": record.candidate_indices,
                "dot_product": record.dot_product,
                "scaled_score": record.scaled_score,
                "compatibility_bias": record.compatibility_bias,
                "logits_before_tanh": record.logits_before_tanh,
                "logits_after_tanh": record.logits_after_tanh,
                "mask": record.mask,
                "masked_logits": record.masked_logits,
                "probabilities": record.probabilities,
                "recomputed_probabilities": record.recomputed_probabilities,
                "probability_sums": record.probability_sums,
            }
        )
        partial.compatibility = record


__all__ = [
    "AAFMRecord",
    "AAFMReference",
    "AAFMStatistics",
    "CompatibilityRecord",
    "CompatibilityReference",
    "UpperStaticTrace",
    "UpperStepTrace",
    "UpperTraceRun",
    "UpperTraceSession",
    "aafm_official_statistics",
    "aafm_stable_reference",
    "compatibility_reference",
]
