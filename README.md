# PyEPO

<p align="center">
  <img width="420" src="images/logo1.png" alt="PyEPO" />
</p>

<p align="center">
  <a href="https://pypi.org/project/pyepo/"><img src="https://img.shields.io/pypi/v/pyepo.svg?style=flat-square" alt="PyPI version" /></a>
  <a href="https://pypi.org/project/pyepo/"><img src="https://img.shields.io/pypi/pyversions/pyepo.svg?style=flat-square" alt="Python" /></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square" alt="License: MIT" /></a>
  <a href="https://github.com/khalil-research/PyEPO/stargazers"><img src="https://img.shields.io/github/stars/khalil-research/PyEPO?style=flat-square" alt="GitHub Stars" /></a>
  <br />
  <a href="https://github.com/khalil-research/PyEPO/actions/workflows/test.yml"><img src="https://img.shields.io/github/actions/workflow/status/khalil-research/PyEPO/test.yml?branch=main&amp;style=flat-square&amp;label=tests" alt="Tests" /></a>
  <a href="https://coveralls.io/github/khalil-research/PyEPO?branch=main"><img src="https://img.shields.io/coverallsCoverage/github/khalil-research/PyEPO?branch=main&amp;style=flat-square" alt="Coverage" /></a>
  <a href="https://khalil-research.github.io/PyEPO"><img src="https://img.shields.io/github/actions/workflow/status/khalil-research/PyEPO/docs.yml?branch=main&amp;style=flat-square&amp;label=docs" alt="Docs" /></a>
  <a href="https://pepy.tech/project/pyepo"><img src="https://img.shields.io/badge/dynamic/json?url=https://pypistats.org/api/packages/pyepo/recent&amp;query=%24.data.last_month&amp;label=downloads&amp;suffix=/month&amp;style=flat-square" alt="PyPI Downloads" /></a>
</p>

<p align="center">
  <a href="https://khalil-research.github.io/PyEPO"><b>Documentation</b></a> |
  <a href="#tutorials"><b>Tutorials</b></a> |
  <a href="https://link.springer.com/article/10.1007/s12532-024-00255-x"><b>Paper</b></a>
</p>

PyEPO is a Python library for end-to-end predict-then-optimize (decision-focused learning) with PyTorch and JAX. It trains models that predict the linear objective coefficients of an optimization problem with a fixed feasible region, using the quality of the resulting decisions rather than prediction accuracy alone.

An optimization model can be defined in PyEPO's symbolic modeling language, built directly with a supported solver, or provided through the `optModel` interface.

## Learning Framework

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="images/learning_framework_e2e_dark.svg" />
    <img width="100%" src="images/learning_framework_e2e_light.svg" alt="End-to-end predict-then-optimize: data, prediction model, optimization solver, and decision loss, with forward predictions and backward training signals." />
  </picture>
</p>

## Quickstart

We recommend Gurobi or COPT for training that involves repeated mixed-integer solves. The example below uses Gurobi:

```bash
pip install "pyepo[gurobi]"
```

### PyTorch

The following example trains a linear predictor for the multidimensional knapsack problem with the SPO+ loss. The item weights and capacities are fixed; the item values are predicted from features.

```python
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
```

To use COPT, install `pyepo[copt]` and set `backend="copt"`. Both Gurobi and COPT offer free academic licenses, and this small example also runs with their size-limited licenses. OR-Tools is an open-source alternative (`pyepo[ortools]`, `backend="ortools"`). See [Solver Backends](#solver-backends) for other options.

### JAX

The JAX frontend, `pyepo.func.jax`, provides the corresponding training methods for use with `jax.grad`. Install the additional dependencies:

```bash
pip install "jax[cpu]" "pyepo[jaxdev]"
```

Using the same optimization model, training data, and test loader:

```python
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
```

MPAX provides a GPU-native, batched solving path for continuous LPs. See the [JAX frontend guide](https://khalil-research.github.io/PyEPO/content/frontends/jax.html) and [Notebook 10](https://colab.research.google.com/github/khalil-research/PyEPO/blob/main/notebooks/10%20JAX%20Frontend.ipynb) for jitted training and backend-specific options.

## Features

- **Optimization modeling:** Define problems with `pyepo.dsl`, use built-in models (shortest path, knapsack, TSP, VRP, and portfolio optimization, depending on the backend), or implement a custom `optModel`.
- **Datasets:** Generate synthetic data and construct datasets with optimal decisions and objective values. kNN-smoothed targets are available for [robust decision-focused learning](https://www.ijcai.org/proceedings/2024/538).
- **Training:** PyTorch and JAX frontends with decision-focused methods spanning the seven families below.
- **Evaluation:** Evaluate predictors using MSE, [regret and unambiguous regret](https://khalil-research.github.io/PyEPO/content/getting_started/evaluation.html), and compare with [two-stage baselines](https://khalil-research.github.io/PyEPO/content/advanced/twostage.html).
- **Computation:** Parallel solving of mini-batches with a worker pool, solution-pool caching for supported methods, and GPU batch solving with [MPAX](https://github.com/MIT-Lu-Lab/MPAX).

### Training Methods

| Family | Methods |
| --- | --- |
| Surrogate losses | [SPO+](https://doi.org/10.1287/mnsc.2020.3922), [PG](https://proceedings.neurips.cc/paper_files/paper/2024/hash/907a9fb75a408f6c3a2ae1bf84c39e44-Abstract-Conference.html) |
| Perturbed methods | [DPO, PFYL](https://papers.nips.cc/paper/2020/hash/6bb56208f672af0dd65451f869fedfd9-Abstract.html) (additive and multiplicative; API: `DPO`, `PFY`), [I-MLE](https://proceedings.neurips.cc/paper_files/paper/2021/hash/7a430339c10c642c4b2251756fd1b484-Abstract.html), [AI-MLE](https://ojs.aaai.org/index.php/AAAI/article/view/26103) |
| Regularized methods | [RFWO, RFYL](https://arxiv.org/abs/2207.13513) (API: `RFWO`, `RFY`) |
| Black-box methods | [DBB](https://openreview.net/forum?id=BkevoJSYPB), [NID](https://openreview.net/forum?id=JZMR727O29) |
| Cone-aligned estimation | [CaVE](https://link.springer.com/chapter/10.1007/978-3-031-60599-4_12) |
| Contrastive methods | [NCE, CMAP](https://www.ijcai.org/proceedings/2021/390) |
| Learning to rank | [Pointwise, pairwise, and listwise LTR](https://proceedings.mlr.press/v162/mandi22a.html) |

See the [training methods guide](https://khalil-research.github.io/PyEPO/content/getting_started/function.html) for method selection, signatures, and training examples.

For binary linear programs, **CaVE** uses binding-constraint normals at the true optimum to train the predicted costs. It requires a Gurobi-backed model for extracting these normals and Clarabel for the cone projection. In the CVRP-20 example from Notebook 04 (`num_data=1000`, 10 epochs, single process), CaVE+ trains 8.2 times faster than SPO+; CaVE-Hybrid with `solve_ratio=0.3` trains 10.5 times faster than SPO+, with higher final regret. See the [CaVE guide](https://khalil-research.github.io/PyEPO/content/advanced/cave.html).

## Installation and Solver Backends

PyEPO requires Python 3.9 or later. A solver backend must be installed separately or through a package extra. Availability depends on the Python version and solver.

### Installation

From PyPI:

```bash
pip install pyepo
```

From Anaconda Cloud:

```bash
conda install -c pyepo pyepo
```

From source:

```bash
git clone -b main --depth 1 https://github.com/khalil-research/PyEPO.git
pip install ./PyEPO/pkg
```

### Solver Backends

| Backend | Install | Supported problem types |
| --- | --- | --- |
| [Gurobi](https://www.gurobi.com/) (default, recommended) | `pip install "pyepo[gurobi]"` | LP, MIP, QP, QCP; license required |
| [COPT](https://www.shanshu.ai/copt) (recommended) | `pip install "pyepo[copt]"` | LP, MIP, QP, QCP; license required |
| [Pyomo](http://www.pyomo.org/) | `pip install "pyepo[pyomo]"` | Depends on the selected solver (e.g., HiGHS, GLPK, CBC) |
| [OR-Tools](https://developers.google.com/optimization) | `pip install "pyepo[ortools]"` | LP, MIP |
| [MPAX](https://github.com/MIT-Lu-Lab/MPAX) | `pip install "pyepo[mpax]"` | Continuous LP, QP |

Pyomo requires a separate compatible solver. MPAX is a continuous solver and relaxes integer and binary variables to their bounds. The DSL can compile supported fixed quadratic objectives for solving, but PyEPO's training methods and regret metrics require linear objectives.

The `cave` extra installs Clarabel, and `jaxdev` installs Flax and Optax. See the [installation guide](https://khalil-research.github.io/PyEPO/content/install.html) and [solver backend guide](https://khalil-research.github.io/PyEPO/content/solver_backends.html) for more details.

## Tutorials

The following notebooks open in Google Colab.

### Getting Started

- [01 Optimization Model](https://colab.research.google.com/github/khalil-research/PyEPO/blob/main/notebooks/01%20Optimization%20Model.ipynb): define an optimization model.
- [02 Optimization Dataset](https://colab.research.google.com/github/khalil-research/PyEPO/blob/main/notebooks/02%20Optimization%20Dataset.ipynb): generate data and use `optDataset`.
- [03 Training and Testing](https://colab.research.google.com/github/khalil-research/PyEPO/blob/main/notebooks/03%20Training%20and%20Testing.ipynb): train and evaluate predictors on shortest path problems.

### Methods

- [04 CaVE for Binary Linear Programs](https://colab.research.google.com/github/khalil-research/PyEPO/blob/main/notebooks/04%20CaVE%20for%20Binary%20Linear%20Programs.ipynb): train with the cone-aligned CaVE loss.
- [08 kNN Robust Losses](https://colab.research.google.com/github/khalil-research/PyEPO/blob/main/notebooks/08%20kNN%20Robust%20Losses.ipynb): train with `optDatasetKNN`.

### Applications

- [05 2D Knapsack Solution Visualization](https://colab.research.google.com/github/khalil-research/PyEPO/blob/main/notebooks/05%202D%20Knapsack%20Solution%20Visualization.ipynb): visualize knapsack solutions.
- [06 Warcraft Shortest Path](https://colab.research.google.com/github/khalil-research/PyEPO/blob/main/notebooks/06%20Warcraft%20Shortest%20Path.ipynb): learn to predict shortest paths from terrain images.
- [07 Real-World Energy Scheduling](https://colab.research.google.com/github/khalil-research/PyEPO/blob/main/notebooks/07%20Real-World%20Energy%20Scheduling.ipynb): apply PyEPO to an energy scheduling dataset.

### GPU and JAX

- [09 Solving on MPAX with PDHG](https://colab.research.google.com/github/khalil-research/PyEPO/blob/main/notebooks/09%20Solving%20on%20MPAX%20with%20PDHG.ipynb): solve batches of LPs on a GPU.
- [10 JAX Frontend](https://colab.research.google.com/github/khalil-research/PyEPO/blob/main/notebooks/10%20JAX%20Frontend.ipynb): train PyEPO losses in JAX/Flax with `jax.grad`.

The slides from the PyEPO tutorial at ACC 2024 are available [here](https://github.com/khalil-research/PyEPO/blob/main/slides/PyEPO.pdf).

## Reproducing the Paper

The code and instructions for reproducing the experiments in the PyEPO paper are available in the [MPC branch](https://github.com/khalil-research/PyEPO/tree/MPC). The [paper-results branch](https://github.com/khalil-research/PyEPO/tree/paper-results) contains the [per-trial experimental results](https://github.com/khalil-research/PyEPO/tree/paper-results/res), along with the original experimental code and plotting notebooks.

Both branches use earlier versions of PyEPO. The library has since undergone substantial updates and performance improvements, so rerunning the experiments with the current version may yield different numerical results and runtimes.

## Contributing

Bug reports and feature requests are welcome in [GitHub Issues](https://github.com/khalil-research/PyEPO/issues). Contributions may be submitted as pull requests.

## Citation

If you use PyEPO in your research, please cite:

[PyEPO: A PyTorch-based End-to-End Predict-then-Optimize Library for Linear and Integer Programming](https://link.springer.com/article/10.1007/s12532-024-00255-x) (Mathematical Programming Computation, 2024).

```bibtex
@article{tang2024,
  title={PyEPO: a PyTorch-based end-to-end predict-then-optimize library for linear and integer programming},
  author={Tang, Bo and Khalil, Elias B},
  journal={Mathematical Programming Computation},
  issn={1867-2957},
  doi={10.1007/s12532-024-00255-x},
  year={2024},
  month={July},
  publisher={Springer}
}
```

If you use the CaVE loss, please also cite:

```bibtex
@inproceedings{tang2024cave,
  title={CaVE: A Cone-Aligned Approach for Fast Predict-then-Optimize with Binary Linear Programs},
  author={Tang, Bo and Khalil, Elias B},
  booktitle={Integration of Constraint Programming, Artificial Intelligence, and Operations Research},
  pages={193--210},
  year={2024},
  publisher={Springer}
}
```

The [documentation](https://khalil-research.github.io/PyEPO/content/ref.html) contains the full list of references for the training methods.

## License

PyEPO is licensed under the [MIT License](LICENSE).
