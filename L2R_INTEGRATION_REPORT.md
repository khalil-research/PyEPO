# PyEPO × L2R V0.1 端到端集成报告

日期：2026-12-16
环境：Windows，CPU 推理，Python 3.12.13（`C:\Users\spsye\PyEPO\.venv\Scripts\python.exe`），pytest 9.2.0，PyEPO 2.2.7 可编辑安装，真实 checkpoint `C:\Users\spsye\L2R\pretrained\cvrp_best.pt`。

本阶段没有修改 L2R 网络架构、没有重新训练 checkpoint；在 PyEPO 中注册了 `backend="l2r"` 工厂分发，没有引入 Gurobi 或新的大型依赖。

> 后续更新：本阶段代码已提交并推送到用户 fork 的 `feature/pyeop-integration` 分支；`L2R/` 源码与预训练权重也已内置到 PyEPO 仓库，默认路径解析会在 `../L2R` 之后尝试仓库内置的 `./L2R`。

## 1. 实际新增与修改的文件

新增：

- `PyEPO/pkg/pyepo/model/l2r/geometry.py`：成本矩阵到二维坐标的恢复。
- `PyEPO/tests/test_l2r_geometry.py`：几何模块独立单元测试（25 项）。
- `PyEPO/tests/test_l2r_integration.py`：预设路线 Adapter 契约 + 真实 checkpoint 端到端测试 + 工厂 API 测试（27 项）。
- `PyEPO/L2R_INTEGRATION_REPORT.md`：本报告。

修改：

- `PyEPO/pkg/pyepo/model/l2r/vrp.py`：把 `L2RVRPModel` 连接到真实 `L2RSolver`；增加严格可行性检查、真实调用错误包装、按当前成本恢复坐标、固定坐标一致性检查、路径解析和通用模块名隔离。
- `PyEPO/pkg/pyepo/model/l2r/__init__.py`：导出 `cost_to_coordinates`、`L2RGeometryError`、`L2RSolutionError`、`L2RVRPModel`。
- `PyEPO/pkg/pyepo/model/predefined.py`：在 `_BACKENDS` 中注册 `"l2r": "pyepo.model.l2r"`；`vrpModel(..., backend="l2r")` 支持默认 `formulation="RCI"` 和等价别名 `"L2R"`，将 `l2r_path`、`checkpoint_path`、`device`、`coords` 等 kwargs 转发给 `L2RVRPModel`。
- `PyEPO/pkg/pyepo/model/__init__.py`：将 `l2r` 加入可选 backend 暴露列表，支持 `from pyepo.model import l2r`。

工作区中原有的未提交内容（`demo_l2r.py`、`.vscode/`、L2R 仓库中的 `inference.py`、`test_inference.py`、`INFERENCE_REPORT.md` 等）均保留，没有覆盖或回退。

## 2. 成本矩阵恢复坐标的实现

`cost_to_coordinates(C, *, tolerance=1e-6, return_error=False)` 位于 `PyEPO/pkg/pyepo/model/l2r/geometry.py`。

1. 输入检查：必须是有限的实数方阵（`N × N`），拒绝复数、非方阵、NaN、Inf；使用相对容差 `tolerance * max|C|`。先检查对称性、非负性和零对角线；明显的负成本、非对称矩阵、零对角线非零都会抛出 `L2RGeometryError`（继承自 `ValueError`）。不会用绝对值、截断或平移边权来修改原目标。
2. 以节点 0（仓库）为原点构造 Gram 矩阵：
   `G_ij = (C_i0^2 + C_j0^2 - C_ij^2) / 2`。
3. 对 Gram 矩阵做特征分解，取最大的两个非负特征值及对应特征向量恢复二维坐标；仓库坐标固定为原点。负特征值超过相对容差时报告“不可嵌入欧氏空间”；有效维数大于 2（例如三维/四维距离、高维单纯形）时报告“不能精确嵌入二维”。
4. 用恢复坐标重新计算距离矩阵，返回相对 Frobenius 重建误差 `||D_restored - C||_F / ||C||_F`；`return_error=True` 时返回 `(coords, error)`。误差超过容差也抛出 `L2RGeometryError`。
5. 共线节点和重复坐标可以恢复（退化特征值按相对容差处理）；全零成本矩阵返回全零坐标、误差 0，不产生 NaN。
6. 恢复坐标允许与原坐标相差旋转、反射和平移；测试比较的是距离矩阵而不是坐标逐元素值。没有分别缩放两个坐标轴。

## 3. `L2RVRPModel` 到真实 `L2RSolver` 的连接

主要流程：

```python
model = L2RVRPModel(
    num_nodes=20, demands=demands, capacity=50, num_vehicle=10,
    # 可选：l2r_path=..., checkpoint_path=..., device="cpu", coords=...
)
model.setObj(c)
x, obj = model.solve()
```

- 配置项：`l2r_path`、`checkpoint_path`、`device="cpu"`、`coords=None`。没有把个人电脑绝对路径写死为唯一方式；默认可以从环境变量、checkpoint 所在目录、PyEPO 同级 `L2R` 目录以及仓库内置 `L2R` 目录发现，且检查 `inference.py` 是否存在。
- 权重懒加载并缓存：同一模型对象多次 `solve()` 只创建一次求解器、只加载一次权重。`_get_solver()` 返回的求解器在 `setObj()` 后复用。
- 每次 `setObj()` 保存当前一维成本向量并还原成完整对称成本矩阵，清空上一次诊断信息。每次 `solve()` 都基于**当前**成本矩阵恢复坐标：没有固定 `coords` 时直接恢复；传入固定 `coords` 且其两两距离与当前成本只差统一正比例缩放时使用固定坐标，否则发出警告并用当前成本恢复坐标（允许统一正比例缩放，不做逐轴缩放）。
- `_run_l2r()` 调用真实的 `L2RSolver.solve(coords, demands, capacity)`，返回 L2R 路线列表；不包含任何预设路线 fallback。
- `routes_to_x()` 严格检查每条路线：仓库开始/结束、非空、客户节点合法、无重复访问、路线至少两个客户（拒绝单客户路线）、容量约束、路线数不超过 `num_vehicle`、每个客户恰好访问一次，并按 PyEPO 原有 `edges` 顺序构造 0/1 决策向量。违反时抛出 `L2RSolutionError`，不返回非法 x。
- 若 L2R 推理或其返回路线非法，异常类型是 `L2RSolutionError`，错误信息明确说明“这是启发式求解失败，不代表 CVRP 实例没有可行解”；不会谎报数学不可行。
- 没有修改 `vrpABBase` / `optModel` 的原契约；`get_config()`、`copy()`、`rebuild()`、`to_spec()` 均已通过测试。
- 通过局部隔离 `L2R` 顶层通用模块名（`env`、`model`、`inference`、`problem`、`utils`）避免与 PyEPO 的通用模块名冲突；求解后不把 L2R 的通用模块名留在 `sys.modules` 中。

### 3.1 PyEPO Backend 注册与目标 API

现在可以通过 PyEPO 正式工厂入口创建 L2R 求解模型，无需直接导入内部类：

```python
from pyepo.model import vrpModel

model = vrpModel(
    num_nodes=21,
    demands=demands,
    capacity=50,
    num_vehicle=5,
    backend="l2r",
    checkpoint_path=r"C:\Users\spsye\L2R\pretrained\cvrp_best.pt",
)

model.setObj(c)
x, obj = model.solve()
```

- `vrpModel(..., backend="l2r")` 默认 `formulation="RCI"` 也可以用；`formulation="L2R"` 是等价别名；`formulation="MTZ"` 或其他未知值会抛出 `ValueError: unknown VRP formulation`，不会隐式忽略。
- `l2r_path`、`checkpoint_path`、`device`、`coords` 作为 kwargs 原样转发到 `L2RVRPModel`；不传 `l2r_path` 时由 checkpoint 所在目录自动发现 L2R 仓库。
- `from pyepo.model import l2r` 可用，且 `"l2r"` 出现在 `pyepo.model.__all__` 中。
- `l2r` 目前仅注册 CVRP（`vrpModel`）；对 `shortestPathModel`、`knapsackModel` 等使用 `backend="l2r"` 会明确报 `this problem is not available on backend 'l2r'`。
- 真实 checkpoint 的目标 API 测试通过：`num_nodes=21` 的 CVRP-20 实例返回 shape 为 `(210,)` 的合法 0/1 决策向量，`obj == c @ x`，路线 3 条、无单客户路线、车辆数不超过 5、坐标重建误差 `3.2804445415967296e-16`。

## 4. 实际端到端运行命令

在 PowerShell 中执行：

```powershell
cd C:\Users\spsye\PyEPO
.\.venv\Scripts\python.exe -m pytest tests\test_l2r_geometry.py tests\test_l2r_integration.py -v
```

保留的原预设路线 Adapter 演示：

```powershell
cd C:\Users\spsye\PyEPO
.\.venv\Scripts\python.exe demo_l2r.py
```

运行结果：10 条边，决策向量 `[1,1,1,1,1,0,0,0,0,1]`，目标值 `25.0`。

## 5. 所有测试结果

最终结果：**52 passed in 5.81s**（25 项几何测试 + 27 项集成测试）。

几何测试覆盖：已知二维三角形、随机二维坐标、共线节点、重复坐标、全零成本、统一缩放、相对浮点噪声容差、8 类非法矩阵、6 类非法 tolerance、三角不等式违反、三维距离、四维单纯形/高维距离、明显非对称矩阵。结果全部 PASSED。

集成测试覆盖：

- 测试 A：已知二维坐标 → 成本矩阵 → 恢复坐标，比较距离矩阵，PASSED。
- 测试 B：真实 checkpoint 下 `model.setObj(c); x, obj = model.solve()`；验证 x 由真实 `L2RSolver`（模块名 `inference`）产生，shape 正确、严格二值、`obj == c @ x`、目标值有限、路线满足 PyEPO 可行域，PASSED。
- 测试 C：同一模型对象依次 `setObj(c1); solve()` 与 `setObj(c2); solve()`；验证当前成本恢复坐标被使用、求解器复用、两次 x 不同，PASSED。
- 测试 D：负成本、三角不等式违反、三维距离不支持并明确报错；固定坐标统一正比例缩放可用；固定坐标与当前成本不兼容时回退到当前成本恢复；非法固定坐标被拒绝，全部 PASSED。
- 测试 E：单客户路线、超容量、车辆数量超限、重复访问、客户覆盖缺失、路线未回到仓库均被 `routes_to_x` 拒绝；模拟 `_run_l2r` 返回这些路线时 `solve()` 抛 `L2RSolutionError` 且包含“不代表问题不可行”的说明，全部 PASSED。
- 原有 Adapter 契约、`copy()` / `rebuild()` / `get_config()` / `to_spec()` 可序列化、默认路径与 checkpoint 发现、通用模块名不泄漏、零成本干净报错，全部 PASSED。
- 测试 F（PyEPO 工厂 Backend）：`from pyepo.model import vrpModel` 与 `l2r` 暴露、`num_nodes=21` 真实 checkpoint 端到端求解、x 严格二值且 `obj == c @ x`、3 条路线满足容量/覆盖/车辆数/无单客户路线；选项转发与 `formulation="L2R"`；未知 formulation、未知 backend、l2r 不支持的 shortestPath/knapsack 工厂请求均明确报错，全部 PASSED。

开发过程中曾出现 2 项失败并已修复，最终结果以上述 52 项为准：

1. `costToNumpy` 默认把成本转换成 float32，导致 `obj` 与 float64 `c @ x` 有约 `5.9e-8` 的舍入差。现在 `setObj` 使用 `dtype=np.float64` 保留输入精度，测试中 `obj == c @ x` 严格成立。
2. 动态测试最初选择的坐标种子产生单客户路线，被可行性检查正确拒绝；改为两个已验证可行且 x 不同的固定种子（2 和 15）。

补充回归检查（PyEPO 包内完整非 slow 测试，`cd pkg; ..\.venv\Scripts\python.exe -m pytest -q -m "not slow"`）：**316 passed, 893 skipped, 8 deselected, 4 failed**。4 项失败均为 `Gurobi is not installed. Please install gurobipy to use this feature.`，与本次 backend 注册前一致；没有新增回归，按任务约束未安装 Gurobi。

## 6. 至少两个不同成本矩阵下的求解结果

固定客户与需求：`official_instance(seed=7, n=20)`，即仓库 + 19 个客户，需求为 `[5, 3, 9, 8, 2, 5, 9, 8, 7, 6, 1, 7, 5, 1, 3, 5, 7, 5, 6]`，容量 50，车辆上限 10。（PyEPO 的 `num_nodes=20` 包含仓库，因此客户数为 19。）

| 实例 | 成本来源坐标 | 路线数 | x 中 1 的个数 | 目标值 obj | 坐标重建误差 |
|---|---|---:|---:|---:|---:|
| 基准 seed7 | `default_rng(7)` | 3 | 22 | `5.776470177240164` | `3.1831422942025283e-16` |
| c1 | `default_rng(2)` | 3 | 22 | `4.772757699643667` | `3.8196377716247034e-16` |
| c2 | `default_rng(15)` | 3 | 22 | `4.287450768714114` | `3.828761774295516e-16` |

基准（seed7）真实路线：

```text
[0, 4, 1, 19, 17, 11, 18, 15, 14, 8, 0]     载重 44
[0, 7, 5, 10, 16, 6, 12, 3, 2, 0]          载重 46
[0, 13, 9, 0]                               载重 12
```

c1（坐标种子 2）真实路线：

```text
[0, 4, 15, 12, 16, 11, 8, 19, 1, 5, 0]     载重 45
[0, 10, 7, 6, 13, 2, 18, 17, 0]             载重 40
[0, 9, 3, 14, 0]                            载重 17
```

c2（坐标种子 15）真实路线：

```text
[0, 3, 2, 1, 17, 8, 18, 16, 19, 0]          载重 48
[0, 13, 15, 14, 7, 10, 4, 11, 9, 6, 0]      载重 45
[0, 12, 5, 0]                               载重 9
```

三个实例均满足：每个客户恰好一次、每条路线仓库开始/结束、每条路线有两个及以上客户、每路线载重不超过 50、路线数 3 不超过 10。

### 6.1 通过 `vrpModel(..., backend="l2r")` 的真实目标 API 实例

使用 `official_instance(seed=7, n=21)` 的 21 个节点（20 个客户），需求为 `[2, 5, 9, 8, 7, 6, 1, 7, 5, 1, 3, 5, 7, 5, 6, 8, 7, 4, 6, 6]`（总需求 108），容量 50，`num_vehicle=5`，只传入 `checkpoint_path`：

```python
model = vrpModel(
    21, demands, capacity=50, num_vehicle=5,
    backend="l2r", checkpoint_path=CHECKPOINT,
)
model.setObj(c)
x, obj = model.solve()
```

实际结果：

- `x.shape = (210,)`，`x` 中 1 的个数为 23，严格 0/1；`obj = 5.620210469707012`，`obj - c @ x == 0.0`。
- 3 条真实路线：
  - `[0, 8, 4, 1, 19, 17, 11, 18, 15, 14, 0]`，9 个客户，载重 48
  - `[0, 7, 5, 10, 16, 6, 12, 3, 20, 2, 0]`，9 个客户，载重 48
  - `[0, 13, 9, 0]`，2 个客户，载重 12
- 路线数 3 ≤ 5，无单客户路线；每个客户恰好一次；每条路线从仓库出发并返回仓库；各路线载重均不超过容量 50。
- 坐标来源为 `cost_reconstruction`，相对重建误差 `3.2804445415967296e-16`。

## 7. x 的差异、目标值及可行性

同一个 `L2RVRPModel` 对象依次 `setObj(c1) → solve()`、`setObj(c2) → solve()` 的实际结果：

- 目标值：`obj1 = 4.772757699643667`，`obj2 = 4.287450768714114`；两者都严格等于对应成本向量与决策向量的点积（float64）。
- x 形状：`(190,)`（20 节点完全图的 190 条无向边）；两次 x 都严格为 0/1，且 1 的个数均为 22（19 条客户访问边 + 3 条返回仓库边）。
- c1 的 x 中为 1 的边索引：`[3, 4, 8, 9, 13, 16, 22, 36, 47, 52, 59, 64, 80, 99, 105, 114, 126, 134, 158, 164, 165, 187]`。
- c2 的 x 中为 1 的边索引：`[2, 4, 5, 11, 12, 18, 19, 34, 37, 75, 76, 91, 101, 114, 118, 132, 133, 136, 170, 175, 185, 186]`。
- 两次决策向量不同的索引共 40 个：`[2, 3, 5, 8, 9, 11, 12, 13, 16, 18, 19, 22, 34, 36, 37, 47, 52, 59, 64, 75, 76, 80, 91, 99, 101, 105, 118, 126, 132, 133, 134, 136, 158, 164, 165, 170, 175, 185, 186, 187]`。
- 两次路线均由 L2R 真实推理产生，目标值不同、路线不同，且均通过 PyEPO 可行域独立检查；这证明坐标恢复使用的是当前成本而非第一次缓存的坐标。

## 8. 坐标重建误差

三个真实运行实例的相对 Frobenius 误差分别为：

- seed7：`3.1831422942025283e-16`
- c1：`3.8196377716247034e-16`
- c2：`3.828761774295516e-16`

均在浮点机器精度量级，远小于 `1e-6` 容差；上述 21 节点目标 API 实例的相对重建误差为 `3.2804445415967296e-16`。此前用 float32 舍入成本时误差约为 `3.46e-08`，保留 float64 后降为上述值。独立几何测试也验证了三角不等式违反、三维和高维距离会被明确拒绝，而不是被强行投影到二维。

## 9. 模型加载及推理耗时

在 CPU 上使用独立新进程测试（`pytest` 之外的原型基准），同一模型对象先构造模型、首次创建求解器，然后连续求解：

| 操作 | 耗时 |
|---|---:|
| 构造 `L2RVRPModel` | 约 0.00025 s |
| 首次求解器加载：导入 L2R `inference` 模块 + `torch.load` checkpoint | 约 0.060 s |
| seed7 单次 `solve()`（求解器已加载后） | 约 0.214 s |
| c1 单次 `solve()` | 约 0.136 s |
| c2 单次 `solve()` | 约 0.113 s |
| 单次 `setObj()` | 约 0.00013–0.00018 s |

通过 `vrpModel(..., backend="l2r")` 在另一独立新进程中测得：构造模型约 `0.00038 s`；首次 `setObj + solve`（包含求解器创建与 checkpoint 加载）约 `0.359 s`；同一对象第二次 `solve` 约 `0.120 s`。

说明：这些是单次运行的墙钟时间（Windows、CPU、文件已缓存），仅用于量级参考；未启用 GPU/CUDA。同一模型对象权重只加载一次，`setObj()` 不会重新加载 checkpoint。

## 10. 当前未解决的问题

1. **启发式可行域限制**：L2R 预训练模型是启发式求解器，会返回单客户路线或车辆数超过 `num_vehicle` 的路线；当前版本按用户要求严格拒绝，不会进行路线修复，也不会放宽 PyEPO 约束。例如在 seed7 的需求下扫描 42 个坐标种子，有 19 个因单客户路线被 `L2RSolutionError` 拒绝，仅 23 个通过当前可行性检查。这是模型/可行域匹配问题，不代表数学问题无可行解。
2. **全零成本矩阵**：`cost_to_coordinates` 能恢复全零坐标且不产生 NaN；但端到端真实 L2R 求解在零成本退化实例上返回 18 条路线（含单客户），被严格的可行域检查拒绝并抛出 `L2RSolutionError`（“Too many vehicles: L2R used 18 routes, but the model allows 10...”）。没有对退化实例进行修复。
3. 当前只保证 CPU 推理路径；GPU/CUDA 路径未配置、未测时。
4. 当前 `L2RVRPModel` 只能处理可由二维欧氏距离矩阵表示的成本（允许对称、非负、零对角和统一正比例缩放）；负成本、非欧氏距离、三维及以上距离会明确报不支持。
5. 根目录新增测试 `tests\` 不在 `pkg\pyproject.toml` 的默认 `testpaths` 内，需要像本报告命令那样显式指定测试文件；本阶段未修改包配置文件。
6. 没有实现可选的路线修复；已注册 `vrpModel` 的 `backend="l2r"` 分发，但没有为其他问题工厂注册 L2R，也没有提交 commit 或 push。

## 11. 是否真正实现 `setObj(c) → solve() → (x, obj)`

**是。** `L2RVRPModel.solve()` 会基于最近一次 `setObj(c)` 的成本矩阵恢复坐标，调用本地 L2R 仓库中的真实 `L2RSolver`（加载 `cvrp_best.pt`），将返回路线严格转换为 PyEPO 的 0/1 决策向量 `x`，并返回 `(x, float(c @ x))`。测试 B/C 和上面的 seed7/c1/c2 实际运行共同证明：没有预设路线 fallback、没有静态缓存坐标，推理是真实执行的。目标 API `from pyepo.model import vrpModel; model = vrpModel(..., backend="l2r", checkpoint_path=...); model.setObj(c); x, obj = model.solve()` 也已在真实 CVRP-20 实例上通过验证。
