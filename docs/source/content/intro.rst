Introduction
============

Predict-then-optimize problems arise when optimization requires quantities that
are not known at decision time, such as future prices, travel times or rewards.
A predictor maps observed features :math:`\mathbf{x}` to objective coefficients
:math:`\hat{\mathbf{c}}`. An optimization solver uses these predictions to select
a decision.

Problem formulation
-------------------

For a fixed feasible region :math:`\mathcal{S}`, consider

.. math::

   \mathbf{w}^*(\mathbf{c}) \in
   \operatorname*{argmin}_{\mathbf{w}\in\mathcal{S}}
   \mathbf{c}^\top\mathbf{w}.

At prediction time the true costs :math:`\mathbf{c}` are unknown; the decision is
:math:`\mathbf{w}^*(\hat{\mathbf{c}})`. A useful predictor produces good decisions
under the true costs. Two predictors with similar mean squared error can yield
very different decisions. Conversely, noticeably different cost predictions
can return the same optimum.

PyEPO also supports maximization problems. The predicted coefficients must
enter the objective linearly; the feasible region is fixed across instances.

Two-stage and end-to-end learning
---------------------------------

In two-stage learning, the predictor is trained on a prediction loss such as
mean squared error, and optimization is performed with the predicted costs.
In end-to-end learning (also called decision-focused learning), the optimization
problem is part of training. Since a discrete optimizer is not ordinarily
differentiable with respect to its cost coefficients, PyEPO provides surrogate
losses and gradient estimators that supply training signals.

.. raw:: html

   <div class="framework" tabindex="0" role="group" aria-label="End-to-end learning framework">
     <img class="diagram-light" src="../_static/learning_framework_e2e_light.svg" alt="Data, prediction model, optimization problem and decision loss, connected by forward predictions and backward training signals." />
     <img class="diagram-dark" src="../_static/learning_framework_e2e_dark.svg" alt="Data, prediction model, optimization problem and decision loss, connected by forward predictions and backward training signals." />
   </div>

A training dataset contains feature-cost pairs :math:`(\mathbf{x},\mathbf{c})`.
Some methods instead use observed optimal decisions
:math:`(\mathbf{x},\mathbf{w})` or additional information about the optimum.
The method determines which supervision is required.

How PyEPO fits together
-----------------------

* :doc:`getting_started/model`: define a model with ``pyepo.dsl``, use a built-in
  problem, or implement the ``optModel`` interface.
* :doc:`getting_started/data`: construct datasets containing features, costs,
  and precomputed optimal solutions and objective values.
* :doc:`getting_started/function`: train a predictor using ``pyepo.func``
  (PyTorch) or ``pyepo.func.jax`` (JAX).
* :doc:`getting_started/evaluation`: measure decisions on held-out instances.
* :doc:`solver_backends`: choose the solver that fits your problem and method.

For a complete example, follow the :doc:`quickstart <getting_started/workflow>`.
For two-stage comparisons, see :doc:`advanced/twostage`.

Publication
-----------

PyEPO is the library described in `PyEPO: A PyTorch-based End-to-End
Predict-then-Optimize Library for Linear and Integer Programming
<https://link.springer.com/article/10.1007/s12532-024-00255-x>`_
(Mathematical Programming Computation, 2024). See :doc:`ref` for citations
and the original experiments.
