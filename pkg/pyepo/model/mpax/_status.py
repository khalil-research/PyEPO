"""MPAX termination checks shared by the model, datasets and training frontends."""

from __future__ import annotations

import logging

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_batching import custom_vmap
from jax.experimental import io_callback
from mpax.termination import TerminationStatus

logger = logging.getLogger(__name__)

_warned_limit_statuses: set[int] = set()


@jax.jit
def _summarize_result(sol, obj, status):
    """Summarize the most severe solve status or non-finite result."""
    status = jnp.asarray(status).reshape(-1)
    if status.size == 0:
        return jnp.zeros(3, dtype=jnp.int32)
    finite = jnp.all(jnp.isfinite(sol), axis=-1).reshape(-1) & jnp.isfinite(obj).reshape(-1)
    optimal = status == int(TerminationStatus.OPTIMAL)
    limited = (status == int(TerminationStatus.ITERATION_LIMIT)) | (
        status == int(TerminationStatus.TIME_LIMIT)
    )
    priority = jnp.where(~finite, 3, jnp.where(optimal, 0, jnp.where(limited, 1, 2)))
    index = jnp.argmax(priority)
    return jnp.stack((priority[index], index, status[index])).astype(jnp.int32)


def _report_result(summary):
    """Report the diagnostic on the host and acknowledge only accepted solves."""
    priority, index, status = map(int, np.asarray(summary))
    if priority:
        try:
            name = TerminationStatus(status).name
        except ValueError:
            name = f"UNKNOWN({status})"
        if priority >= 2:
            reason = "a non-finite solution or objective" if priority == 3 else "no valid solution"
            raise RuntimeError(f"MPAX returned {reason} (status={name}, batch index={index}).")
        # Keep finite iteration/time-limit iterates available for approximate
        # training, but do not silently label them as certified optima.
        if status not in _warned_limit_statuses:
            _warned_limit_statuses.add(status)
            logger.warning(
                "MPAX reached %s (e.g. batch index=%d); the returned solution "
                "is approximate and may be suboptimal or infeasible. "
                "Exact training labels and regret require an optimal solve.",
                name,
                index,
            )
    return np.int32(0)


@custom_vmap
def _check_traced_result(summary):
    # An effectful callback raises at runtime under jax.jit (rather than
    # converting a tracer to Python bool). There is no host callback for a
    # successful batch. The returned acknowledgement gates use of the result.
    return jax.lax.cond(
        summary[0] != 0,
        lambda s: io_callback(_report_result, jax.ShapeDtypeStruct((), jnp.int32), s),
        lambda _: jnp.int32(0),
        summary,
    )


@_check_traced_result.def_vmap
def _check_mapped_result(axis_size, in_batched, summary):
    # Avoid vmap-of-cond with IO effects: report the most severe diagnostic
    # across externally mapped batches, sharing the acknowledgement.
    if not in_batched[0]:
        return _check_traced_result(summary), False
    if axis_size == 0:
        return jnp.int32(0), False
    return _check_traced_result(summary[jnp.argmax(summary[:, 0])]), False


def check_result(sol, obj, status):
    """Reject invalid results and warn for finite iteration/time-limit iterates."""
    summary = _summarize_result(jax.lax.stop_gradient(sol), jax.lax.stop_gradient(obj), status)
    if isinstance(summary, jax.core.Tracer):
        accepted = _check_traced_result(summary) == 0
        # Keep the check connected to either output, including when the
        # downstream loss consumes only the solution or only the objective.
        return jnp.where(accepted, sol, jnp.nan), jnp.where(accepted, obj, jnp.nan)
    _report_result(summary)
    return sol, obj
