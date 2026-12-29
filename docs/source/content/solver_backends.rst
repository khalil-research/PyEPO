Solver Backends
+++++++++++++++

``PyEPO`` separates the training frontend from the optimization backend. A
backend supplies the ``optModel`` interface: update the objective with
``setObj`` and solve with ``solve``. Most training methods use this interface,
provided the backend supports the problem class and the operations required
by the method. CaVE requires Gurobi for extracting binding-constraint normals
and Clarabel for projection.
Models with a quadratic objective are solve-only; training methods and
regret metrics require a linear objective.

For repeated mixed-integer solves, we recommend Gurobi or COPT; both offer
free academic licenses. OR-Tools and Pyomo with an open solver are alternatives
when a commercial license is unavailable.

Supported Backends
==================

.. list-table::
   :header-rows: 1
   :widths: 10 22 26 42

   * - Backend
     - License
     - Problem classes
     - Notes
   * - ``gurobi``
     - commercial, free academic license
     - LP, MIP, QP, quadratic constraints
     - default backend with lazy-constraint callbacks (TSP DFJ, VRP RCI) and cut recycling
   * - ``copt``
     - commercial, free academic license
     - LP, MIP, QP, quadratic constraints
     - lazy-constraint callbacks (TSP DFJ, VRP RCI)
   * - ``pyomo``
     - open (the modeling layer)
     - whatever the chosen solver supports
     - ``solver=`` names the engine: GLPK, CBC, HiGHS, SCIP, or a licensed solver. QP needs a QP-capable solver
   * - ``ortools``
     - open
     - LP, MIP (no quadratics)
     - pywraplp with ``solver=`` (default ``"scip"``). The CP-SAT variant handles integer-only models
   * - ``mpax``
     - open
     - LP, QP
     - JAX-based first-order (PDHG) solver on GPU. Solves whole batches at once. **Continuous only**: integer variables are relaxed with a warning

Selecting a Backend
===================

The DSL ``compile`` and the built-in model factories take a ``backend``
keyword, so a supported problem definition can be compiled to different installed backends:

.. code-block:: python

   optmodel = prob.compile(backend="gurobi")
   optmodel = prob.compile(backend="pyomo", solver="appsi_highs")   # open solver
   optmodel = prob.compile(backend="mpax")                          # LP/QP on GPU

   model = pyepo.model.shortestPathModel(grid)                      # default Gurobi
   model = pyepo.model.shortestPathModel(grid, backend="ortools", solver="scip")

Solver Parameters
=================

``compile`` and the model factories forward keyword arguments to the backend.
``timelimit=`` (seconds) sets a time limit where supported. Other keywords
pass through as native solver parameters where the backend accepts them.

.. code-block:: python

   prob.compile(backend="gurobi", timelimit=10)
   prob.compile(backend="gurobi", MIPGap=0.01)

The full per-backend keyword table is in :doc:`getting_started/model/dsl`.

MPAX: GPU Batch Solving
=======================

MPAX solves an entire mini-batch in one GPU dispatch, so ``optDataset``
construction and each training step avoid the per-instance solver loop. With
the JAX frontend, the solve is traceable and a compatible training step compiles
under ``jax.jit`` (see :doc:`frontends/jax`). The PyTorch frontend uses the
same batched solve through a DLPack bridge. PDHG is a continuous first-order
method, so integer and binary variables are relaxed to their bounds. Solutions
may therefore be fractional. PyEPO warns when this relaxation is used.

PyEPO checks the termination status of each MPAX solve. It raises an error
for primal or dual infeasibility, numerical failures, unexpected statuses,
and non-finite results. Finite iterates returned at an iteration or time
limit are accepted with a warning, but are not guaranteed to be feasible or
optimal.

Related Pages
=============

* :doc:`getting_started/model` documents model definition, backend selection, and the solver-parameter table.
* :doc:`install` lists the pip extras that install each backend.
