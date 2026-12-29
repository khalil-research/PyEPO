Evaluation
++++++++++


Regret
======

Regret measures the objective value lost by acting on predicted coefficients
rather than true coefficients. Let :math:`z^*(\mathbf{c}) =
\mathbf{c}^\top\mathbf{w}^*(\mathbf{c})`. For minimization and maximization,
respectively,

.. math::

   \ell(\hat{\mathbf{c}},\mathbf{c}) =
   \begin{cases}
      \mathbf{c}^\top\mathbf{w}^*(\hat{\mathbf{c}})-z^*(\mathbf{c}),
         & \text{minimization},\\
      z^*(\mathbf{c})-\mathbf{c}^\top\mathbf{w}^*(\hat{\mathbf{c}}),
         & \text{maximization}.
   \end{cases}

For models with known linear objective terms, the implementation evaluates
the full true objective (including fixed terms).

Evaluate on a held-out test set. By default, ``pyepo.metric.regret`` reports
normalized regret,
:math:`\sum_i \ell_i / \sum_i |z^*(\mathbf{c}_i)|`, with an additive denominator
stabilizer of :math:`10^{-8}` in the implementation. This is a ratio of sums, not the mean of
individual relative regrets. Use ``reduction="sum"``, ``"mean"``, or
``"none"`` for unnormalized total, mean, or per-instance regret.
Set ``processes=0`` to use all available cores.

.. autofunction:: pyepo.metric.regret
    :noindex:

.. code-block:: python

   import pyepo

   regret = pyepo.metric.regret(predmodel, optmodel, testloader)


Unambiguous Regret
==================

A predicted objective can have multiple optimal solutions. Ordinary regret
scores the solution returned by the solver, which may depend on its
tie-breaking rule. Write :math:`W^*(\hat{\mathbf{c}})` for the set of optimal
solutions under the predicted objective. Unambiguous regret scores the worst
decision in this set:

.. math::

   \ell_{\mathrm{u}}(\hat{\mathbf{c}},\mathbf{c}) =
   \begin{cases}
     \max_{\mathbf{w}\in W^*(\hat{\mathbf{c}})}
       \mathbf{c}^\top\mathbf{w} - z^*(\mathbf{c}), & \text{minimization},\\
     z^*(\mathbf{c}) - \min_{\mathbf{w}\in W^*(\hat{\mathbf{c}})}
       \mathbf{c}^\top\mathbf{w}, & \text{maximization}.
   \end{cases}

.. image:: ../../images/regret.png
  :width: 650
  :alt: Illustration of regret under different predicted-optimal solutions
  :class: light-bg

``unambRegret`` returns only the normalized value. It does not expose a ``reduction`` option. For each instance, it adds a constraint that restricts the feasible region to the tie set and then re-solves for the worst case. It rounds predicted costs using the specified ``tolerance`` before restricting the tie set. This makes it slower than ``regret`` and requires a backend that implements ``addConstr``.

.. autofunction:: pyepo.metric.unambRegret
    :noindex:

.. code-block:: python

   import pyepo

   regret = pyepo.metric.unambRegret(predmodel, optmodel, testloader)
