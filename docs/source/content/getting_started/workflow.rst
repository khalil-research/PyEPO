Quickstart
++++++++++

Train a linear predictor for a multidimensional knapsack problem with the
SPO+ loss. Item weights and capacities are fixed; item values vary across
instances and are predicted from their features.

Install
========

We recommend Gurobi or COPT for training with repeated mixed-integer solves.
This example uses Gurobi.

.. code-block:: console

   pip install "pyepo[gurobi]"

Both offer free academic licenses, and this small example also runs with their
size-limited licenses. For COPT, install ``pyepo[copt]`` and set
``backend="copt"``. For a license-free setup, install ``pyepo[ortools]``
and use ``backend="ortools"``.

PyTorch
========

.. code-block:: python

   import pyepo
   from pyepo import EPO, dsl
   import torch
   from torch import nn
   from torch.utils.data import DataLoader

   torch.manual_seed(0)

   # Generate data and define the optimization problem
   num_items = 10
   weights, features, costs = pyepo.data.knapsack.genData(
       200, 5, num_items, 3, deg=2, noise_width=0.1, seed=135,
   )
   capacity = (weights.sum(axis=1) * 0.5).astype(int)

   x = dsl.Variable(num_items, vtype=EPO.BINARY)
   c = dsl.Parameter(num_items)
   problem = dsl.Problem(dsl.Maximize(c @ x), [weights @ x <= capacity])
   optmodel = problem.compile(backend="gurobi")

   # Prepare the training and test datasets
   train = pyepo.data.dataset.optDataset(optmodel, features[:160], costs[:160])
   test = pyepo.data.dataset.optDataset(optmodel, features[160:], costs[160:])
   trainloader = DataLoader(train, batch_size=32, shuffle=True)
   testloader = DataLoader(test, batch_size=32)

   # Train with SPO+
   predmodel = nn.Linear(5, num_items)
   spo = pyepo.func.SPOPlus(optmodel, processes=1)
   optimizer = torch.optim.Adam(predmodel.parameters(), lr=1e-2)

   for epoch in range(10):
       for xb, cb, wb, zb in trainloader:
           loss = spo(predmodel(xb), cb, wb, zb)
           optimizer.zero_grad()
           loss.backward()
           optimizer.step()

   print(f"Test regret: {pyepo.metric.regret(predmodel, optmodel, testloader):.2%}")


The dataset solves the optimization problem under each true cost vector once.
A batch contains features, true costs, optimal decisions and optimal objective
values. SPO+ uses these values and the predicted costs to construct a
surrogate loss for regret.

The final line measures decision quality on the 40 held-out instances, not
the training set. For experiments, use a separate validation set for model and
hyperparameter selection. A reported regret close to 0% means the decisions
are close to optimal in aggregate under the true costs.

JAX
===

Install JAX, Flax, and Optax:

.. code-block:: console

   pip install "jax[cpu]" "pyepo[jaxdev]"

Run the PyTorch example through dataset construction, then use the JAX
training loop below instead of the PyTorch training loop:

.. code-block:: python

   import jax
   import jax.numpy as jnp
   import optax
   from flax import linen as nn
   from pyepo.func.jax import SPOPlus

   predmodel = nn.Dense(optmodel.num_cost)
   params = predmodel.init(jax.random.PRNGKey(0), jnp.asarray(features[:1], dtype=jnp.float32))
   spo = SPOPlus(optmodel, reduction="mean")
   optimizer = optax.adam(1e-2)
   opt_state = optimizer.init(params)

   for epoch in range(10):
       for batch in trainloader:
           xb, cb, wb, zb = (jnp.asarray(a.numpy()) for a in batch)
           grads = jax.grad(lambda p: spo(predmodel.apply(p, xb), cb, wb, zb))(params)
           updates, opt_state = optimizer.update(grads, opt_state)
           params = optax.apply_updates(params, updates)

   def predict(feats):
       return predmodel.apply(params, jnp.asarray(feats))

   print(f"Test regret: {pyepo.metric.regret(predict, optmodel, testloader):.2%}")


For GPU-native batch solving of continuous linear programs with MPAX, and
JIT-compatible training, see :doc:`../frontends/jax`. The binary knapsack
model above requires a solver that respects integrality.

.. _core-steps:

Next Steps
==========

#. :doc:`model`: define your own optimization problem.
#. :doc:`data`: prepare synthetic or real-world training data.
#. :doc:`function`: choose a method and train the predictor.
#. :doc:`evaluation`: evaluate decision quality.
#. :doc:`../notebooks`: explore complete runnable notebooks.
