PyEPO
=====

**Decision-focused learning with PyTorch and JAX**

``PyEPO`` is a Python library for predict-then-optimize. It provides training
methods for predicting the objective coefficients of optimization problems
with a fixed feasible region, with the aim of minimizing decision error.

.. raw:: html

   <div class="framework" tabindex="0" role="group" aria-label="End-to-end learning framework">
     <img class="diagram-light" src="_static/learning_framework_e2e_light.svg" alt="Data, prediction model, optimization problem and decision loss, connected by forward predictions and backward training signals." />
     <img class="diagram-dark" src="_static/learning_framework_e2e_dark.svg" alt="Data, prediction model, optimization problem and decision loss, connected by forward predictions and backward training signals." />
   </div>

Start Here
++++++++++

.. container:: home-links

   .. container:: home-link

      :doc:`Quickstart <content/getting_started/workflow>`

      Train a knapsack predictor with SPO+ and evaluate test regret.

   .. container:: home-link

      :doc:`Installation <content/install>`

      Install PyEPO and choose a solver for your problem.

   .. container:: home-link

      :doc:`Training Methods <content/getting_started/function>`

      Compare losses, gradient estimators and their inputs.

   .. container:: home-link

      :doc:`Tutorial Notebooks <content/notebooks>`

      Run examples in Colab, from basic models to real-world problems.

Install and Run
+++++++++++++++

We recommend Gurobi or COPT for repeated mixed-integer solves. Install PyEPO
with Gurobi to follow the :doc:`quickstart <content/getting_started/workflow>`:

.. code-block:: console

   pip install "pyepo[gurobi]"

Both offer free academic licenses. OR-Tools is an open-source alternative.
See :doc:`content/solver_backends` for supported problem classes and
backend-specific options.

.. _where-to-go-next:

User Guide
++++++++++

* :doc:`content/intro`: problem formulation and decision-focused learning.
* :doc:`content/getting_started/model`: DSL, built-in models, and custom interfaces.
* :doc:`content/frontends/jax`: JAX training and MPAX batch solving.
* :doc:`content/api`: classes and functions.

PyEPO is open source under the MIT license.
`Source on GitHub <https://github.com/khalil-research/PyEPO>`_ ·
`Paper <https://link.springer.com/article/10.1007/s12532-024-00255-x>`_ ·
`PyPI <https://pypi.org/project/pyepo/>`_

.. toctree::
   :maxdepth: 2
   :caption: Getting Started
   :hidden:

   content/intro
   content/install
   Quickstart <content/getting_started/workflow>

.. toctree::
   :maxdepth: 2
   :caption: User Guide
   :hidden:

   content/getting_started/model
   content/getting_started/data
   content/getting_started/function
   content/getting_started/evaluation
   content/frontends/pytorch
   content/frontends/jax
   content/solver_backends

.. toctree::
   :maxdepth: 2
   :caption: Advanced Topics
   :hidden:

   content/advanced/twostage
   content/advanced/pool
   content/advanced/cave
   content/advanced/knn

.. toctree::
   :maxdepth: 2
   :caption: Resources
   :hidden:

   content/notebooks
   content/ref

.. toctree::
   :maxdepth: 2
   :caption: API Reference
   :hidden:

   content/api
   All modules <autoapi/index>
