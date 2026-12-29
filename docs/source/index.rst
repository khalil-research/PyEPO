PyEPO
=====

**Decision-focused learning with PyTorch and JAX**

PyEPO trains predictors for optimization problems with unknown linear objective
coefficients and a fixed feasible region. Instead of learning only to predict
costs accurately, you can train a model directly on the quality of the decisions
it produces.

.. raw:: html

   <div class="framework" tabindex="0" role="group" aria-label="End-to-end learning framework">
     <img class="diagram-light" src="_static/learning_framework_e2e_light.svg" alt="Data, prediction model, optimization problem and decision loss, connected by forward predictions and backward training signals." />
     <img class="diagram-dark" src="_static/learning_framework_e2e_dark.svg" alt="Data, prediction model, optimization problem and decision loss, connected by forward predictions and backward training signals." />
   </div>

Start here
----------

.. container:: home-links

   .. container:: home-link

      :doc:`Quickstart <content/getting_started/workflow>`

      Train a knapsack predictor with SPO+ and evaluate test regret.

   .. container:: home-link

      :doc:`Installation <content/install>`

      Install PyEPO and choose a solver for your problem.

   .. container:: home-link

      :doc:`Training methods <content/getting_started/function>`

      Compare losses, gradient estimators and their inputs.

   .. container:: home-link

      :doc:`Tutorial notebooks <content/notebooks>`

      Run examples in Colab, from basic models to real-world problems.

Install and run
---------------

We recommend Gurobi or COPT for repeated mixed-integer solves. Install PyEPO
with Gurobi to follow the :doc:`quickstart <content/getting_started/workflow>`:

.. code-block:: console

   pip install "pyepo[gurobi]"

Both offer free academic licenses. OR-Tools is an open-source alternative.
See :doc:`content/solver_backends` for supported problem classes and
backend-specific options.

Where to go next
----------------

* New to decision-focused learning? Read :doc:`content/intro` for the formulation.
* Already have a solver model? See :doc:`content/getting_started/model` for the DSL, built-in models and custom interfaces.
* Using JAX? See :doc:`content/frontends/jax` for training and GPU batch solving with MPAX.
* Looking for a class or function? Use :doc:`content/api` or the search box.

PyEPO is open source under the MIT license.
`Source on GitHub <https://github.com/khalil-research/PyEPO>`_ ·
`Paper <https://link.springer.com/article/10.1007/s12532-024-00255-x>`_ ·
`PyPI <https://pypi.org/project/pyepo/>`_

.. toctree::
   :maxdepth: 2
   :caption: Get started
   :hidden:

   content/intro
   content/install
   Quickstart <content/getting_started/workflow>

.. toctree::
   :maxdepth: 2
   :caption: User guide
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
   :caption: Advanced topics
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
   :caption: API reference
   :hidden:

   content/api
   All modules <autoapi/index>
