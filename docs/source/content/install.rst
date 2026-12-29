Installation
++++++++++++

``PyEPO`` requires Python 3.9 or later. We recommend an isolated environment.
Solver and frontend availability depends on the Python version and platform.

.. _pip-install:

From PyPI
=========

Install from `PyPI <https://pypi.org/project/pyepo/>`_ with Gurobi or COPT,
which we recommend for repeated mixed-integer solves:

.. code-block:: console

   pip install "pyepo[gurobi]"

or

.. code-block:: console

   pip install "pyepo[copt]"

Both offer free academic licenses and size-limited licenses suitable for small
examples. If you prefer a license-free solver, use OR-Tools:

.. code-block:: console

   pip install "pyepo[ortools]"

A bare ``pip install pyepo`` installs the core package and PyTorch, but not a
solver. The default backend is Gurobi; specify another backend when compiling
the model if necessary.

.. _solvers:

Optional Dependencies
=====================

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Extra
     - Installs
   * - ``gurobi``
     - Gurobi Python interface
   * - ``copt``
     - COPT Python interface
   * - ``ortools``
     - Google OR-Tools
   * - ``pyomo``
     - Pyomo modeling interface; install the chosen solver separately
   * - ``mpax``
     - MPAX and JAX, for continuous GPU/batched solving
   * - ``cave``
     - Clarabel for CaVE; also install ``gurobi`` for label extraction
   * - ``jaxdev``
     - Flax and Optax, for the JAX training examples
   * - ``all``
     - Solver extras and Clarabel (not Flax, Optax, Auto-sklearn or development dependencies)

To use JAX with a non-MPAX solver:

.. code-block:: console

   pip install "jax[cpu]" "pyepo[jaxdev]"

For GPU JAX installations, follow the
`JAX installation guide <https://docs.jax.dev/en/latest/installation.html>`_.

.. _conda-install:

From Anaconda Cloud
===================

Install from `Anaconda Cloud <https://anaconda.org/pyepo/pyepo>`_ with:

.. code-block:: console

   conda install -c pyepo pyepo

Install a supported solver separately.

.. _install-from-source:

From Source
===========

.. code-block:: console

   git clone -b main --depth 1 https://github.com/khalil-research/PyEPO.git
   pip install ./PyEPO/pkg

Verify the Installation
=======================

.. code-block:: console

   python -c "import pyepo; print(pyepo.__version__)"

Then follow the :doc:`quickstart <getting_started/workflow>` to verify that your
solver works. See :doc:`solver_backends` for solver limitations.
