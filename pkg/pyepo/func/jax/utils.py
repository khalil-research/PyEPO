#!/usr/bin/env python
"""
Utility functions for the JAX frontend
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from pyepo.func._common import is_minimize, solution_pool_tolerance
from pyepo.func.utils import _solve_batch_np
from pyepo.model.mpax import optMpaxModel
from pyepo.utils import objective_offset

try:
    from jax.extend.core import concrete_or_error as _concrete_or_error
except ImportError:  # older jax
    from jax.core import concrete_or_error as _concrete_or_error


def _concretizable(x):
    """Whether x is concrete (eager / eager grad) rather than a jit-traced abstract value."""
    try:
        _concrete_or_error(None, x)
    except jax.errors.ConcretizationTypeError:
        return False
    return True


def _check_jit_caching(cost, module):
    """Raise a clear error if a pool-caching side effect is traced under jax.jit."""
    if module.solpool is not None and not _concretizable(cost):
        raise RuntimeError(
            "JAX pool caching is not supported under jax.jit; run the loss eagerly "
            "(call jax.grad without wrapping it in jax.jit)."
        )


def _check_jit_key(cost, key):
    """Raise a clear error if the implicit RNG (key=None) is traced under jax.jit."""
    if key is None and not _concretizable(cost):
        raise RuntimeError(
            "Implicit RNG (key=None) is constant-folded under jax.jit (or other abstract "
            "tracing); pass a fresh key per step, e.g. loss(..., key=jax.random.fold_in(key, step))."
        )


def _solve_or_cache(cost, module):
    """
    A function to solve a batch or reuse the solution pool
    """
    _check_jit_caching(cost, module)
    if module._branch_rng.uniform() <= module.solve_ratio:
        sol, obj = _solve_batch(cost, module.optmodel, module.processes, module.pool)
        # grow the pool
        if module.solpool is not None:
            module.solpool = _update_solution_pool(sol, module.solpool)
        return sol, obj
    # reuse the pool
    return _cache_in_pass(cost, module.optmodel, module.solpool)


def _solve_batch(cost, optmodel, processes=1, pool=None):
    """
    A function to solve a batch of costs for the JAX frontend
    """
    # MPAX solves natively; any other backend via pure_callback
    if isinstance(optmodel, optMpaxModel):
        return _solve_batch_mpax(cost, optmodel)
    return _solve_batch_callback(cost, optmodel, processes, pool)


def _solve_batch_mpax(cost, optmodel):
    """
    A function to solve natively with MPAX
    """
    from pyepo.model.mpax._status import check_result

    # change sign for maximization
    minimize = is_minimize(optmodel.modelSense)
    cc = cost if minimize else -cost
    # batch solving with runtime status validation under jax.jit
    sol, obj, status = optmodel.batch_optimize(cc)
    sol, obj = check_result(sol, obj, status)
    # obj in true sense
    if not minimize:
        obj = -obj
    # add the bare objective constant
    offset = objective_offset(optmodel)
    if offset:
        obj = obj + offset
    return sol, obj


def _solve_batch_callback(cost, optmodel, processes=1, pool=None):
    """
    A function to solve via jax.pure_callback over the shared numpy solver
    """
    b, n = cost.shape
    # Match the frontend precision (float64 when JAX x64 is enabled), without
    # changing the default float32 callback path.
    dtype = jnp.result_type(cost.dtype, jnp.float32)

    def _np_solve(c_np):
        # solve on host
        return _solve_batch_np(np.asarray(c_np, dtype=dtype), optmodel, processes, pool)

    out = (
        jax.ShapeDtypeStruct((b, n), dtype),
        jax.ShapeDtypeStruct((b,), dtype),
    )
    return jax.pure_callback(_np_solve, out, cost)


def _update_solution_pool(sol, solpool):
    """
    A function to append rows of sol not already in the pool
    """
    sol_uniq = jnp.unique(sol, axis=0)
    # capped L1-tolerance dedup: first-order solvers re-emit near-identical vertices
    tol = solution_pool_tolerance(sol.shape[-1])
    dists = jnp.sum(jnp.abs(sol_uniq[:, None, :] - solpool[None, :, :]), axis=-1)
    is_new = jnp.all(dists > tol, axis=1)
    # host-side gather: the number of new rows is data-dependent
    new_rows = np.asarray(sol_uniq)[np.asarray(is_new)]
    if new_rows.shape[0]:
        solpool = jnp.concatenate([solpool, jnp.asarray(new_rows)], axis=0)
    return solpool


def _cache_in_pass(cost, optmodel, solpool):
    """
    A function to pick the best pool member per instance for cost
    """
    solpool_obj = cost @ solpool.T
    select = jnp.argmin if is_minimize(optmodel.modelSense) else jnp.argmax
    ind = select(solpool_obj, axis=1)
    obj = jnp.take_along_axis(solpool_obj, ind[:, None], axis=1).squeeze(1)
    # add the bare objective constant
    offset = objective_offset(optmodel)
    if offset:
        obj = obj + offset
    return solpool[ind], obj


def _grow_solpool(module, pred_cost):
    """
    A function to re-solve the predicted cost and grow the module's solution pool
    """
    _check_jit_caching(pred_cost, module)
    if module._branch_rng.uniform() <= module.solve_ratio:
        sol, _ = _solve_batch(
            jax.lax.stop_gradient(pred_cost), module.optmodel, module.processes, module.pool
        )
        module.solpool = _update_solution_pool(sol, module.solpool)


def _full_cost(pred_cost, optmodel):
    """
    A function to lift a predicted cost to the full objective space
    """
    prob = getattr(optmodel, "problem", None)
    if prob is None:
        return pred_cost
    full = jnp.broadcast_to(
        jnp.asarray(prob.fixed_cost, dtype=pred_cost.dtype),
        (*pred_cost.shape[:-1], prob.num_vars),
    )
    return full.at[..., jnp.asarray(prob.c_pred_index)].add(pred_cost)


def _mask_pred(noises, optmodel):
    """
    A function to zero the perturbation outside the predicted cost positions

    No-op when every variable is predicted (c_pred_index is None); under partial
    prediction the known fixed costs are left unperturbed.
    """
    idx = optmodel.c_pred_index
    if idx is None:
        return noises
    mask = jnp.zeros(noises.shape[-1], dtype=noises.dtype).at[jnp.asarray(idx)].set(1.0)
    return noises * mask


def _sum_gamma_sample(key, kappa, n_iterations, shape):
    """
    A function to sample Sum-of-Gamma perturbation noise
    """
    keys = jax.random.split(key, n_iterations)
    s = jnp.zeros(shape, dtype=jnp.float32)
    for i in range(1, n_iterations + 1):
        s = s + (kappa / i) * jax.random.gamma(keys[i - 1], 1.0 / kappa, shape=shape)
    return (s - jnp.log(n_iterations)) / kappa
