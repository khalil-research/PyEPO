# L2R × PyEPO：第一阶段 TSP 接口适配

本阶段仅实现 PyEPO `optModel` 兼容的近似 TSP 求解器，将已有的 Classical
MDS、Uniform Stress Refinement 与 L2R 预训练推理串成一条最小通路。**不训练、
不修改 L2R 的 Upper/Lower Model、不开展科研实验。**

## 1. 支持的问题类型与边界

- 仅支持**标准对称完全图 TSP**：`num_nodes >= 3`，节点编号 `0..n-1`，无 depot 特殊节点。
- 成本向量 `q` 的长度为 `n(n-1)/2`，每个元素对应无向边 `(i, j)`（`i < j`），
  顺序严格等于 `itertools.combinations(range(n), 2)`，即 `model.edges` 顺序。
- 每条合法 Hamilton 回路恰好选择 `n` 条边。因此对任意统一平移 `q' = q + b·1`，
  所有回路目标值同时增加 `b·n`，最优回路集合不变。
- 支持有限实数成本，包括 SPO+ 扰动产生的负成本；最终目标始终用原始 `q` 计算。
- **近似求解器**：L2R 是贪心神经网络求解器，返回可行路线不意味着全局最优。
  SPO+ 反向传播仅表示框架兼容，其理论次梯度并不一定精确。
- **几何代理限制**：MDS/Stress 给出的是二维代理坐标。L2R 内部搜索仍使用这些
  坐标的（归一化）欧氏距离，而不是任意原始成本矩阵；对非欧氏/高维成本，
  返回路线只是启发式结果，不保证按原始 `q` 最优。
- 本阶段不包含 Static Reduction 改造、Distance Bias 改造、Upper/Lower 重训练、
  2-opt、加权/决策感知 Stress、CVRP/非对称 TSP、SPO+ 数学机制修改。

## 2. 完整调用关系

```text
q (PyEPO cost vector)
  -> C (symmetric cost matrix, diagonal 0)
  -> negative-cost shift b = max(0, -min(q)) (geometry only)
  -> Classical MDS X0 (existing mds.py)
  -> Uniform Stress Refinement X* (existing mds.py)
  -> uniform coordinate normalization X_model = (X* - offset) / scale
  -> real pretrained L2R TSPEnv/TSPUpperModel/TSPLowerModel rollout
  -> Hamiltonian tour -> binary edge decision vector x
  -> original objective z = q @ x
```

### 2.1 成本向量与矩阵

`L2RModel.setObj(q)`：

1. 通过 `pyepo.utils.costToNumpy(..., dtype=float64)` 转为独立 NumPy 副本；
2. 检查维度 `q.shape == (num_cost,)`、有限性（NaN/Inf 报 `ValueError`）；
3. 用 `self.edges` 的同一索引约定填充对称矩阵 `C`，对角线保持 0；
4. 不就地修改调用方的 `q`。

### 2.2 负成本转换

```python
b = max(0.0, -min(q))            # 只影响几何构造
C_shifted = C + b                # 非对角元素平移
np.fill_diagonal(C_shifted, 0.0)  # TSP 对角线保持 0
```

由于每条可行 TSP 回路恰好使用 `n` 条边，对全部可行解统一增加 `b*n`，所以
可行解的相对排序不变。原始 `q` 与 `C` 始终保留；返回目标为 `q @ x`。
Shift 不表示修改了 L2R 的代理距离目标。

### 2.3 Classical MDS 与 Uniform Stress

复用 `pkg/pyepo/model/l2r/mds.py`：

- `D = C ⊙ C`
- `B = -1/2 H D H`，其中 `H = I - 11ᵀ/n`
- 对 `B` 做对称特征值分解，保留最大两个正特征值（按数值容差处理），
  不足补零；节点索引顺序不变。
- 正定且秩 ≤ 2 时精确恢复；正定但秩 > 2 时保留主二维代理；存在显著负特征值时
  截断负谱后取最大两个正特征方向；退化情形显式处理。
- Uniform Stress 目标
  `L(X) = Σ_{i<j} (||x_i - x_j||_2 - C_shifted_ij)^2`，
  使用与目标一致的解析梯度与 L-BFGS-B（带重合坐标/除零保护）。
- 若 MDS 已达到精确表示容差，则跳过 Stress 精修；否则精修结果不劣于初始坐标。
- `L2RModel` 在 `solve()` 中保留以下诊断字段：
  `last_initial_coords` (`X0`)、`last_proxy_coords` (`X*`)、
  `last_initial_stress`、`last_final_stress`、`last_stress_skipped`、
  `last_mds_kind/rank/is_psd`、`last_cost_shift`。

### 2.4 L2R 输入适配与推理

`pyepo.model.l2r.tsp_inference.L2RTSPInference` 从本地 L2R checkout 导入原生
`TSPEnv`、`TSPUpperModel`、`TSPLowerModel`（临时隔离 L2R 的顶层 `env`/`model`
包，避免与宿主 `model` 冲突），按 `test.py` 与 `args.py` 的参数构建并加载
`pretrained/tsp_best.pt`（`weights_only=True`，`eval()`，`greedy`）。

坐标转换仅使用统一比例：

```text
offset = min_i X*_i (按轴)
scale  = max_axis(max_i X*_i - min_i X*_i)
X_model = (X* - offset) / scale       # 落在 [0, 1] 范围内（至少一轴达到 1），不分别缩放两轴
```

原生 rollout 通过 `TSPEnv.load_problems(validation_data={"node_xy": X_model})`
输入 `(1, n, 2)` 的 `float32` Tensor；不调用 L2R 的 `Tester`（避免其 CUDA
统计），不修改网络。诊断字段：`last_initial_coords`（`X0`）、
`last_proxy_coords`（`X*`）、`last_model_coords`（`X_model`）、
`last_normalization_offset/scale`、`last_l2r_input`、`last_tour`、
`last_normalized_tour_distance`。

### 2.5 输出适配与可行性

`L2RModel._tour_to_edge_vector(tour)` 严格验证：

- 节点编号为整数，长度为 `n`，恰为 `0..n-1` 的排列；
- 相邻节点（含末尾回到首节点）不形成自环，每条边只出现一次；
- 映射到 `n` 条边并按 `self.edge_index` 转换为 `0/1` 决策向量 `x`；
- 每个节点度数为 2，且从节点 0 出发可走遍全部节点并回到 0（单一 Hamilton 回路）。

非法路线抛出 `L2RSolutionError`（并明确说明这是启发式求解失败，不代表原 TSP
无可行解）。最终返回：

```python
x, obj = model.solve()   # obj == float(q @ x)，使用原始 q
```

`last_decision_vector`、`last_objective` 同步保存结果。决策变量与
`setObj` 使用的是同一 `self.edges` 边索引约定。

## 3. 调用示例

```python
import numpy as np
from pyepo.model.l2r import L2RModel

num_nodes = 10
coords = np.random.default_rng(7).uniform(size=(num_nodes, 2))
d = np.sqrt(((coords[:, None] - coords[None, :]) ** 2).sum(axis=2))
q = d[np.triu_indices(num_nodes, k=1)]          # PyEPO TSP 成本向量

model = L2RModel(num_nodes)  # 自动查找 ../L2R 或仓库内置 ./L2R
model.setObj(q)                                 # 支持负成本
x, obj = model.solve()

print(model.last_tour)                          # 节点访问序列
print(obj, float(q @ x))                        # 原始成本目标值
print(model.last_initial_coords)                # MDS 初始坐标 X0
print(model.last_proxy_coords)                  # Stress 精修坐标 X*
print(model.last_initial_stress, model.last_final_stress)
print(model.last_l2r_input["node_xy"].shape)    # (1, n, 2)
```

也支持 PyEPO 工厂：

```python
from pyepo.model import tspModel
model = tspModel(10, backend="l2r")
```

未显式给 `l2r_path` 时按顺序尝试：`checkpoint_path` 所属 L2R 根目录、
环境变量 `L2R_PATH`/`L2R_ROOT`、PyEPO 同级 `../L2R`、PyEPO 仓库内置的
`./L2R`。未显式给 `checkpoint_path` 时使用
`<l2r_root>/pretrained/tsp_best.pt`（也可用环境变量
`L2R_TSP_CHECKPOINT`/`L2R_CHECKPOINT`）。权重在构造模型时加载一次，后续
`setObj`/`solve` 不重复加载。

### 仓库内置 L2R

本 PyEPO 仓库内置了 `L2R/` 目录（L2R 源码、`inference.py`、预训练权重、测试
与报告，保留上游 MIT `LICENSE`），因此单独 clone PyEPO 也能运行上面两个 demo
和本目录的测试。本地若同时存在同级开发目录 `../L2R`，默认优先使用它；如需强制
使用仓库内置副本，传入 `l2r_path=Path("L2R")` 即可。

## 4. 运行方式与测试

环境：

```powershell
cd C:\Users\spsye\PyEPO
C:\Users\spsye\PyEPO\.venv\Scripts\python.exe -m pytest tests\test_l2r_tsp.py -v
C:\Users\spsye\PyEPO\.venv\Scripts\python.exe -m pytest tests\test_l2r_geometry.py tests\test_l2r_integration.py tests\test_l2r_pipeline.py tests\test_l2r_tsp.py -v
C:\Users\spsye\PyEPO\.venv\Scripts\python.exe demo_tsp_l2r.py
```

测试覆盖：

1. 成本向量/矩阵/边索引映射、维度与 NaN/Inf 校验、`setObj` 独立副本；
2. 精确二维欧氏实例恢复、Stress 跳过；
3. 非欧氏（3D 欧氏距离）实例生成有限二维代理坐标，Stress 不劣于初始；
4. 负成本统一平移保持所有固定边数回路的排序；
5. 真实 L2R 推理：返回合法 Hamilton 回路、严格二值 `x`、环路边数 `n`；
6. 统一归一化（不使用逐轴独立缩放）、L2R 输入 Tensor 形状/类型/范围；
7. 返回目标值等于原始 `q @ x`；
8. 连续两次 `setObj`/`solve` 不泄漏上一实例状态，权重不重复加载；
9. PyEPO 标准 `SPOPlus` 前向/反向传播冒烟测试；
10. 非法路线/无目标求解/网络失败的明确异常路径。

`demo_tsp_l2r.py` 在 CPU 上运行真实 checkpoint，不需要 Gurobi 或额外依赖。

### 查看实际效果

```powershell
C:\Users\spsye\PyEPO\.venv\Scripts\python.exe show_l2r_effect.py
```

该脚本运行两个固定 demo 实例并生成两张图：

- `l2r_effect_tsp.png`：TSP-10 的 L2R 回路与精确最优回路对比。当前 seed=7 结果：
  L2R 目标值 `3.329906`，精确最优值 `3.134144`，最优性差距 `+6.25%`。
- `l2r_effect_cvrp.png`：CVRP-20 的 L2R 路线图，同时打印每条路线的载重、
  原始成本目标值和几何平移量。

这只是单实例可视化，用来确认“求解器确实运行并产生了可检查的结果”，
不是方法性能实验或统计显著性结论。

![TSP-10 L2R 与精确最优对比](l2r_effect_tsp.png)

![CVRP-20 L2R 路线图](l2r_effect_cvrp.png)

### 4.1 实际运行结果

- `tests/test_l2r_tsp.py`：**12 passed in 5.53s**。
- `tests/test_l2r_geometry.py tests/test_l2r_integration.py tests/test_l2r_pipeline.py tests/test_l2r_tsp.py`：
  **89 passed in 7.09s**。
- PyEPO 非 slow 回归（`pytest pkg\tests -q -m "not slow"`）：**316 passed, 893 skipped,
  8 deselected, 4 failed**；4 个失败均为环境中未安装 Gurobi 导致的
  `ImportError: Gurobi is not installed`（与 L2R 修改无关）。
- `demo_tsp_l2r.py`（n=10，seed=7，CPU，真实 `tsp_best.pt`）：tour
  `[0, 9, 2, 3, 6, 5, 1, 7, 4, 8]`，`x` 有 10 条边，返回目标
  `3.32990579010484 == q @ x`；MDS 类型 `exact_rank_le_2`，Stress 跳过，
  初始/最终 Stress 均为 `3.12e-31`；归一化 scale `0.974986257570247`；
  L2R 归一化 tour 距离 `3.4153361320495605`（与原始成本目标不同）。

## 5. 文件修改清单（本阶段）

新增或修改（均在 PyEPO 仓库）：

- `pkg/pyepo/model/l2r/tsp_inference.py`：原生 L2R TSP 推理适配与模块隔离加载；
- `pkg/pyepo/model/l2r/tsp.py`：`L2RModel(tspABBase)`，含成本平移、MDS/Stress、
  输入适配、严格路线验证和原始目标计算；
- `pkg/pyepo/model/l2r/__init__.py`：导出 `L2RModel`；
- `pkg/pyepo/model/predefined.py`：`tspModel(..., backend="l2r")` 分发；
- `tests/test_l2r_tsp.py`：新增验收测试；
- `demo_tsp_l2r.py`：最小可运行示例；
- `L2R_TSP_README.md`：本文件。

未修改 L2R 仓库中的模型/训练/推理代码，也未引入 Gurobi 或新的大型依赖。

## 6. 尚未完成与已知限制

- 这是接口与最小链路，不是科研实验；未做性能对比、泛化评估或 SPO+ 训练。
- L2R 仍是近似启发式：返回可行回路不等于最优；SPO+ 次梯度可能不精确
  （小型 smoke 测试中甚至可能为零梯度）。
- 当前仅支持对称完全图 TSP；不支持 CVRP、非对称 TSP、带约束 TSP。
- 不保证非欧氏/高维成本实例的代理二维嵌入保留原始最优决策；L2R 内部仍按
  代理欧氏距离搜索。
- 未实现 Static Reduction / Distance Bias 改造、局部搜索及加权/决策感知 Stress。
