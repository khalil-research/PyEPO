# L2R × PyEPO Lecture 12：CVRP 工程基础报告

日期：2026-12-16  
仓库：`C:\Users\spsye\PyEPO`，分支 `feature/pyeop-integration`  
基线提交：`fa6d932`（TSP 实现与数学基础设施已在此前提交中保留）  
环境：Windows，CPU 推理，Python 3.12.13（`C:\Users\spsye\PyEPO\.venv\Scripts\python.exe`），pytest 9.2.0，PyEPO 2.2.7 可编辑安装。  
官方 L2R-CVRP checkpoint：`L2R/pretrained/cvrp_best.pt`。

本次任务是增量工程基础工作：保留已有 TSP 实现与通用数学模块，新增 CVRP 数据模型、参考环境、路线到边向量的转换和审计结论；不修改 L2R 网络结构、权重或训练逻辑，不引入 Gurobi 和新大型依赖，不删除 TSP 代码。

---

## 1. 原有工程结构与复用审计（Phase A）

### 1.1 现有目录与模块

当前 `pkg/pyepo/model/l2r/` 包含：

| 模块 | 用途 | 本次处理 |
|---|---|---|
| `geometry.py` | 成本矩阵的 EDM/Gram 检查与二维坐标恢复 | **直接复用，不修改**；只用于几何距离，替代 L2R 搜索的坐标构造 |
| `mds.py` | Classical MDS、Uniform Stress Refinement、Stress/梯度、EDM 分支处理 | **直接复用，不修改**；对 CVRP 的 `N+1` 个节点同样适用；不假设单条路线或二进制决策 |
| `pipeline.py` | 成本向量→MDS→Stress→L2R CVRP 输入→路线→原始成本目标 | **本次不修改，作为后续集成接口保留**；其中 `adapt_l2r_input` 已按 CVRP 约定处理 depot、客户需求和容量，`_validate_routes` 强制 PyEPO 可行域；其路线检查会拒绝单客户路线，属于 PyEPO 适配层约束，而不是官方 L2R 输出约束 |
| `vrp.py` | 现有 `L2RVRPModel`（PyEPO `vrpABBase` 兼容），调用本地 CVRP `L2RSolver` | **保留，不修改**；已有真实推理、成本向量/矩阵、严格可行性检查和 bundled 路径解析；其 `routes_to_x` 拒绝单客户路线、超容量、重复客户和车辆数超限，符合 PyEPO 可行域但不等于官方 L2R 原始输出域 |
| `tsp.py`、`tsp_inference.py` | 上一阶段 TSP 适配 | **保留为 legacy/独立 benchmark，不修改、不删除** |
| `cvrp.py`（新增） | CVRPProblem、参考 CVRP Environment、路线→边向量转换 | **本次新增** |

### 1.2 复用结论

- **直接复用**：`geometry.py`、`mds.py` 的全部数学设施；`pipeline.py` 的成本平移、坐标输入适配和原始目标计算思想；`vrp.py` 的真实 L2R-CVRP 推理入口和路径解析；`L2R/inference.py`、`L2R/env/CVRPEnv.py`、`L2R/model/CVRPModel.py`（只读审计，不重写）。
- **轻微修改/扩展**：`pkg/pyepo/model/l2r/__init__.py` 增加 CVRP 类型和函数导出；`.vscode/launch.json` 的测试运行项加入新测试文件。
- **本次重新实现为独立参考层**：轻量 `CVRPProblem`、参考 `CVRPEnv`、保留多重数的 `routes_to_edge_vector`。不替代官方 `L2R/env/CVRPEnv.py`，也不改变 PyEPO 后端的可行域。
- **不需要重新实现**：Classical MDS、Stress 优化、L2R Upper/Lower 网络、官方 CVRP Environment、现有 `L2RSolver`。

### 1.3 TSP 专属假设逐项检查

| 假设 | 原 TSP 实现 | 修正后的 CVRP 约定 | 本次处理 |
|---|---|---|---|
| 总节点数 = 客户数 | TSP 无 depot，所有节点都是客户 | `num_customers = N`，总节点 `N+1`，depot 是额外节点 | `CVRPProblem.num_nodes = N+1`；索引显式包含 depot |
| 所有节点只能访问一次 | TSP 每个节点恰好访问一次并形成一条 Hamilton 回路 | 每个客户访问一次；depot 可以在多条路线之间多次返回 | 参考环境允许 depot 多次作为路线终点；禁止连续 depot；客户访问唯一 |
| 默认只有一条闭合路线 | `_tour_to_edge_vector` 强制一条单回路 | CVRP 多车辆、多路线；每条路线 depot 开始/结束 | 参考环境维护 `completed_routes` 和多条路线；不要求单回路 |
| 默认决策向量为二进制 | TSP 每条边选择 0/1 | PyEPO CVRP 后端仍是每条无向边一个二进制变量；但单客户路线使用同一 depot 边两次，对应计数为 2 | `routes_to_edge_vector` 返回真实使用次数（单客户路线为 2），**不裁剪为 1**；该兼容性问题显式记录在下方 |
| 允许多次返回 depot | TSP 不存在 depot 返回 | CVRP 合法路线可多次返回 depot 补给 | 参考环境和官方 L2R env 都允许在非 depot 当前位置返回 depot；连续 depot 非法 |
| 客户需求 | TSP 无需求 | 每个客户有需求，depot 需求为零 | `demands` 长度为 N、**不含 depot**，按客户节点升序排列；`depot_demand == 0` |
| 车辆容量 | TSP 无容量 | 每条路线容量不超过 `capacity`，返回 depot 后恢复容量 | 参考环境维护 `remaining_capacity` 并屏蔽装不下的客户；depot 返回后恢复满容量 |
| 车辆数量限制 | TSP 不适用 | PyEPO `vrpABBase` 有 `num_vehicle`；CVRPProblem 有可选 `max_vehicles`；官方 L2R `CVRPEnv` 没有显式车辆数上限 | 参考环境支持并测试 `max_vehicles`；官方 L2R 的缺少车辆数限制记录为可行域差异 |

### 1.4 测试适用性

- **继续作为回归测试**：`tests/test_l2r_geometry.py`、`tests/test_l2r_integration.py`、`tests/test_l2r_pipeline.py`、`tests/test_l2r_tsp.py`、`tests/test_l2r_bundled.py` 全部保留并运行。
- **不再作为 CVRP 主验收标准，但保留为 legacy/TSP 回归**：TSP 的 Hamilton 单回路边界测试、TSP 负成本平移的“恰好 n 条边”论证、TSP 单路线断言。它们不能直接套用于 CVRP 的 depot 多次返回、容量约束、单客户路线或多车辆。
- **仍适用于当前 PyEPO-CVRP 适配器**：现有 `L2RVRPModel`/`pipeline` 测试中断言“不返回单客户路线、路线数 ≤ num_vehicle、x 为 0/1”仍然有效，因为这是 PyEPO 目标可行域的要求；但需要与新 `routes_to_edge_vector` 的“保留真实边使用次数”区分，不能将转换器输出直接当作 PyEPO 合法二进制解。

---

## 2. 本次修改和新增文件

新增：

- `pkg/pyepo/model/l2r/cvrp.py`：`CVRPProblem` 数据模型、参考 `CVRPEnv`（别名 `CVRPEnvironment`）、`CVRPEnvironmentError`、`routes_to_edge_vector`。
- `tests/test_l2r_cvrp.py`：19 个 CVRP 基础测试（数据模型、环境、边向量转换、目标值一致性、非法输入）。
- `CVRP_ENGINEERING_REPORT.md`：本报告。

修改：

- `pkg/pyepo/model/l2r/__init__.py`：导出新增 CVRP 类型与函数。
- `.vscode/launch.json`：`L2R: Run All Tests` 列表加入 `tests/test_l2r_cvrp.py`。

未修改：

- `pkg/pyepo/model/l2r/geometry.py`、`mds.py`、`pipeline.py`、`vrp.py`、`tsp.py`、`tsp_inference.py`；
- `L2R/` 下任何官方源码、网络结构或 checkpoint；
- PyEPO 现有 VRP 后端、SPO+、训练脚本；
- 现有 TSP 测试文件与实现。

---

## 3. CVRP 数据模型设计（Phase B）

`CVRPProblem` 位于 `pkg/pyepo/model/l2r/cvrp.py`，字段与用户要求一致：

```python
@dataclass
class CVRPProblem:
    num_customers: int
    cost_matrix: np.ndarray
    demands: np.ndarray
    capacity: float
    depot_index: int = 0
    max_vehicles: Optional[int] = None
```

### 3.1 索引与需求约定

- `num_customers = N` 表示**客户数，不含 depot**；总节点数为 `N + 1`。
- 节点编号为 `0 .. N`。默认 `depot_index = 0`；本模块也支持显式合法非零 `depot_index`，并让 `customer_nodes` 返回按节点号升序排列的非 depot 节点。
- `demands` 的 shape 严格为 `(N,)`，**不包含 depot**；按 `customer_nodes` 的升序对应。depot 需求恒为零：
  - `problem.depot_demand == 0.0`
  - `problem.demand(0) == 0.0`（默认 depot=0）
  - 若传入长度为 `N+1`、包含 depot 首项 0 的 demands，会显式抛出 `ValueError`。
- `cost_matrix` 的 shape 为 `(N+1, N+1)`，默认完全图有 `num_edges = N*(N+1)/2` 条无向边；边顺序为 PyEPO 的 `i < j` 上三角顺序（`itertools.combinations` / `np.triu_indices(k=1)` 一致）。
- CVRP100 示例（已测试）：`num_customers=100`，`num_nodes=101`，`num_edges=5050`，`cost_vector().shape==(5050,)`，`cost_matrix.shape==(101,101)`；对二维坐标生成的欧氏成本，`classical_mds(cost_matrix)` 给出 `(101,2)`。

### 3.2 验证规则

- `num_customers`：非布尔整数且至少为 1；
- `capacity`：有限正实数；
- `max_vehicles`：`None` 或正整数；
- `depot_index`：整数且位于 `0 .. N`；
- `demands`：一维有限实数、shape `(N,)`、非负、每个客户需求不超过容量；
- `cost_matrix`：二维有限实数方阵、shape `(N+1,N+1)`、对称（允许浮点相对容差）、对角线为零（允许浮点相对容差）。只清理浮点对称/对角线噪声，不修改非对角成本的符号或数值；
- NaN、Inf、复数、错误维度、非对称、非零对角线、需求超容量等明确抛出 `ValueError`。

### 3.3 一般优化成本与 EDM 距离的区分

- `cost_matrix` 表示**一般优化成本**，允许有限负的非对角边成本，原样保留，绝不自动裁剪为非负数；
- `edm_distances()` 只作为显式的 EDM/MDS 输入出口：如果存在负成本，直接抛出 `ValueError`，说明“EDM/MDS 需要非负距离，矩阵不会被裁剪”；
- 即使非负对称，也不等于自动满足欧氏嵌入；真正的嵌入检查仍由 `geometry.py`/`mds.py` 完成；
- 原始目标始终由原始 `cost_matrix` 计算，代理坐标/L2R reward 仅用于搜索，不替代原始目标。

### 3.4 路线到边向量转换（Phase D）

模块级接口：

```python
routes_to_edge_vector(routes, edge_index) -> np.ndarray
```

以及 `CVRPProblem.routes_to_edge_vector(routes)` 便捷方法。

行为：

- `edge_index` 是 `(i, j)`（`i < j`）到 `0 .. num_edges-1` 的映射，值必须连续完整，避免静默长度错位；
- 按路线相邻节点逐条计数，包含最后的返回 depot 边；
- 返回值是 `float64` 精确使用次数，不做裁剪；
- 单客户路线示例 `[0, 4, 0]`：无向边 `(0, 4)` 的使用次数是 **2.0**，而不是 1.0；这是本题明确要求的审计点；
- 拒绝格式错误：空路线集、未闭合路线、少于一个客户、路线内部出现 depot、路线内部重复客户、自环、跨路线重复访问同一客户、不同路线使用不同 depot、边不在 `edge_index`、非整数节点；
- `CVRPProblem.route_cost(routes)` 使用原始成本向量与转换后的使用次数做内积；因此单客户路线的 depot 边成本被计算两次，且
  `cᵀw = Σ_R Σ_{(i,j)∈R} C_ij`。

---

## 4. 参考 CVRP Environment（Phase C）

`CVRPEnv` 位于同一新模块 `cvrp.py`，是对 CVRP 机制的独立轻量参考实现，不替代官方 `L2R/env/CVRPEnv.py`。

### 4.1 状态

- `problem`：`CVRPProblem`；
- `current_node`：初始为 depot；
- `remaining_capacity`：初始为容量，返回 depot 后恢复；
- `visited_customers`：已访问客户节点集合；
- `selected_sequence`：完整节点动作序列（含 depot 返回标记）；
- `completed_routes`：已闭合路线列表（每条 depot 开始、depot 结束）。

### 4.2 方法与动作

- `reset()`：恢复初始 depot 状态并返回状态快照；
- `feasible_nodes()`：返回当前合法下一动作的确定性列表（按节点号升序，depot 在客户之后追加）；
  - 在 depot：只返回未访问且需求 ≤ 剩余容量的客户，禁止连续 depot；
  - 在客户：返回未访问且装得下的客户；若返回 depot 后仍有足够车辆名额（或所有客户已访问完）则 depot 也可选；
  - 已完成：返回空列表；
- `step(node)`：执行动作并返回状态快照；
  - 访问客户：需求必须 ≤ 剩余容量；更新剩余容量和已访问客户；写入序列；
  - 返回 depot：闭合当前路线，追加到 `completed_routes`，剩余容量恢复为容量，当前节点设为 depot；不允许在 depot 连续再次选择 depot；
  - 达到 `max_vehicles` 时，若仍有未访问客户，返回 depot 会被拒绝，未使用的车辆数不足时 `feasible_nodes()` 也会变空；
  - 非法动作（重复客户、容量不足、连续 depot、超出车辆限制、已结束后继续动作、非法节点）抛出 `CVRPEnvironmentError`，且失败时状态不改变；
- `done()`：所有客户已访问且当前位于 depot，才是 True；只在客户访问完但尚未返回 depot 时仍为 False；
- `get_routes()`：只有 `done()` 为 True 时返回路线的防御性副本；未完成时抛出 `CVRPEnvironmentError`；
- `CVRPEnvironment = CVRPEnv` 为语义别名；`CVRPEnvironmentError` 继承 `RuntimeError`。

该环境允许访问一个客户后直接返回 depot 形成单客户路线（这是 CVRP 路线本身允许的），也允许客户仍有剩余容量时提前返回 depot；它只保证当前动作的容量/访问唯一性/车辆上限可行性，不声称自己进行全局最优路线修复或求解。

---

## 5. 官方 L2R-CVRP 源码审计与推理调用链（Phase E）

审计路径基于当前仓库实际内置源码：`L2R/inference.py`、`L2R/pretrained/cvrp_best.pt`、`L2R/env/CVRPEnv.py`、`L2R/model/CVRPModel.py`、`L2R/Tester.py`、`L2R/test.py`、`L2R/test_config.py`、`L2R/problem/ProblemDef.py`。未修改该目录中任何文件。

### 5.1 调用链

```text
PyEPO 成本向量 q
  -> PyEPO L2RVRPModel / CVRPProblem（保持原始 q；必要时仅用非负几何矩阵）
  -> 二维代理坐标 X*（cost_to_coordinates / MDS + Stress）
  -> L2R L2RSolver.solve(coords, demands, capacity)
       - 归一化：offset = min_axis0(coords)，scale = max(max_x-min_x, max_y-min_y)
         X_model = (X* - offset) / scale（统一比例，不逐轴独立缩放）
       - validation_data:
           depot_xy    : float32 tensor (1, 1, 2)，节点 0 + depot 坐标
           node_xy     : float32 tensor (1, N, 2)，客户 1..N 坐标
           node_demand : float32 tensor (1, N)，demand / capacity
       - CVRPEnv.load_problems(batch=1, problem_size=N, validation_data, device)
           depot 与客户拼接成内部 (1, N+1, 2)
           depot 需求置 0；内部 load 用容量比例 [0,1]
       - env.reset(): load=1, at_the_depot=True, 所有节点可见
       - upper_model.pre_forward(reset_state)
         客户嵌入 = [x, y, normalized_demand]；保存 KV 缓存和 log_scale
       - 每步：
           env.get_upper_input()
             -> cur_dist（归一化坐标距离，静态裁剪最远 10% 客户）
             -> upper scores（AAFM/alpha_attn/alpha_com）
           env.update_cur_scores(upper_scores)
             -> 叠加不可行 mask，按 descending score 排序候选
           env.get_lower_transformed_neighbors()
             -> 候选数 = min(有效客户数, lower_neighbors_num=50)
             -> 局部邻域统一 min-max 归一化 + pairwise distances + demand/load
           lower_model -> greedy 选择下一个节点
           env.step(selected)
             -> 更新当前节点、已访问 mask、load = load - demand
             -> depot 返回时 load 恢复为 1，并闭合一条路线
             -> 按 capacity mask 屏蔽 demand > remaining load 的客户
             -> 所有客户访问完还需返回 depot，之后 finished=True
       - done 时 reward = -归一化坐标下的总路径距离
       - selected_node_list 按 depot 分裂得到 routes
       - L2RSolver._routes_from_sequence 检查每条路线起止 depot、客户唯一
  -> routes
  -> PyEPO 路线到决策向量（严格可行域映射，单客户等不兼容路线抛出 L2RSolutionError）
  -> 原始目标 cᵀx
```

### 5.2 各环节确认

1. **加载自定义实例**：`CVRPEnv.load_problems(..., validation_data=...)` 接收已标准化的 depot/customer 坐标与 capacity-normalized demand；不需要重新训练或改网络。
2. **Depot 与客户格式**：`depot_xy` 单独形状 `(batch,1,2)`；客户 `node_xy` 形状 `(batch, problem_size,2)`；内部拼接后 `depot_node_xy` 为 `(batch, N+1,2)`；depot 为客户序列之前的节点 0。
3. **Demand 归一化**：外部数据按 `demands / capacity` 输入；内部 load 以容量分数表示，初始 1，减客户归一化需求，depot 返回清零/恢复为 1。
4. **剩余容量表示**：`CVRPEnv.load` 内部 `[0,1]` 的容量比例；参考环境用实际容量单位 `remaining_capacity`，并在返回 depot 时恢复。
5. **Upper Model 候选筛选**：`CVRPUpperModel.pre_forward` 编码全部节点；每步 `get_upper_input` 构造有效候选距离和 mask，upper 输出候选分数，`update_cur_scores` 叠加 mask 后对节点排序；`lower_neighbors_num` 限制 Lower 邻域规模（CVRP test_config 为 50）。
6. **Lower Model 最终决策**：`CVRPLowerModel` 在裁剪后的邻域节点上计算解码器/prob，使用 greedy（或配置的 eval 方法）选一个节点；`L2RSolver` 配置 `eval_type="greedy"`。
7. **路线提取**：`selected_node_list` 包含 depot 标记（节点 0）和客户访问序列；按 0 切分得到路线；`_routes_from_sequence` 验证起点/终点为 0 且客户各出现一次。
8. **官方求解器可行域**：见下一节。

### 5.3 官方 L2R-CVRP 可行域

根据 `L2R/env/CVRPEnv.py` 当前源码：

- 每个客户在整条路线集合中只能访问一次（`visited_ninf_flag` 屏蔽已访问节点）；
- 单路线容量以 load 约束，`load >= -epsilon`，需求大于剩余容量的客户被 mask 为 -inf；
- 在非 depot 位置时可选择 depot 返回，depot 返回后 load 恢复为 1；在 depot 时 depot 被 mask，不能连续访问 depot；
- 所有客户访问完，还需要一步选中 depot，`finished` 才为 true；
- 静态 reduction 只修改搜索距离 `cur_dist`（将最远若干客户置 inf），不改变 capacity 可行性 mask；
- 官方 `CVRPEnv` **没有 `num_vehicle` 车辆数参数/上界**；不限制路线条数；允许单客户路线；
- 输出的 reward 是**归一化坐标欧氏路径长度的负值**，不是任意预测边成本的目标值。

---

## 6. L2R 与 PyEPO 的可行域差异（关键审计结论）

### 6.1 PyEPO CVRP 后端实际决策变量

审计 `pkg/pyepo/model/bases.py` 与 `pkg/pyepo/model/grb/vrp.py`（其他后端结构相同，本次不依赖 Gurobi 运行）：

- 决策变量按 `vrpABBase.edges = [(i,j), i<j]` 组织，每个无向边一个成本项；`vrpModel` 的 `num_cost == len(edges)`；
- RCI 后端：无向边变量为 **binary**；客户 `x.sum(i,"*") == 2`；depot 总度数 `x.sum(0,"*") <= 2*num_vehicle`；通过懒割平面加入 rounded-capacity/subtour 约束；求解结果按阈值转为每条无向边 0/1；
- MTZ 后端：内部使用有向 binary 变量，但约束 `x[0,j] + x[j,0] <= 1`，客户入度/出度为 1，depot 出/入车辆数不超过 `num_vehicle`，load 传播约束；对每条无向边的两个方向取值 `.any(axis=1)` 合并为 0/1 决策向量；
- 由于变量是二进制且单客户路线 `[0,j,0]` 需要同一条 depot 边使用两次，PyEPO CVRP 可行域**排除单客户路线**（RCI 文档也明确说明；MTZ 显式通过 `x[0,j]+x[j,0]<=1` 禁止）；现有 `L2RVRPModel.routes_to_x` 同样拒绝单客户路线；
- PyEPO `getTour(sol)` 只针对二值边向量重新构造路线；不存在有向边重复或同一 depot 边计 2 的编码约定。

### 6.2 差异清单与处理

| 项目 | 官方 L2R-CVRP | PyEPO CVRP 目标可行域 | 本阶段处理 |
|---|---|---|---|
| 每条路线客户数 | 可为 1（访问客户后可立即返回 depot） | 不允许单客户路线（二进制无向边无法计同一 depot 边两次） | 参考环境和转换器允许并统计单客户路线；转换器返回计数 2；PyEPO 适配层必须显式拒绝/后续修复，不返回非法 x |
| 车辆数量上限 | 官方 `CVRPEnv` 无 `num_vehicle` 限制 | `num_vehicle` 限制路线数 | PyEPO 适配器保留 `routes_to_x` 的 `len(routes) <= num_vehicle` 检查；官方输出超限需作为不兼容报告 |
| Depot 返回次数/多路线 | 可在非 depot 位置返回，多次补给；路线条数不限 | depot 度数约束 `<= 2*num_vehicle`；每客户度 2；多路线 | 参考环境支持多路线和按需返回；转换器/目标函数按路线边逐条计价 |
| 边变量重复 | 原始路线可能隐含同边多次（尤其单客户路线） | 每无向边一个 0/1 变量 | `routes_to_edge_vector` 不裁剪、保留使用次数；不能直接将计数值 >1 交给二进制模型；当前 `L2RVRPModel` 严格拒绝该情况并抛出 `L2RSolutionError` |
| 成本/目标 | 搜索使用归一化坐标欧氏距离；reward 是代理距离 | 使用原始预测边成本 `c`，目标 `cᵀx` | 保留原始成本与 `CVRPProblem.route_cost`；不把归一化代理距离作为目标；论文/代码层面明确这是启发式 |
| 负成本 | 官方预训练坐标输入本身非负距离 | PyEPO 决策成本 q 可能为负（SPO+ 等） | `CVRPProblem` 保留负的目标成本，不裁剪；`edm_distances()` 对 EDM 路径显式拒绝并说明；现有 CVRP pipeline 仅在几何构造阶段使用受控平移且用原始 q 计目标 |
| 对 depot index 的假设 | 官方节点 0 为 depot | PyEPO `vrpABBase` 节点 0 为 depot | `CVRPProblem`/参考环境支持显式 depot_index（含非零测试）；PyEPO/L2R 适配器仍要求重标为 0，作为未来接口的限制 |

**结论**：当前版本不能把真实 L2R 返回的任意原始路线直接当作合法 PyEPO 二进制 CVRP 解；若路线含单客户、超出 `num_vehicle` 或违反目标可行域，必须显式报告不可行/求解失败。本阶段只识别并记录，不实现路线修复算法，不对边计数裁剪至 1。`L2RSolutionError` 代表启发式适配失败，不能向用户声称原 CVRP 实例数学上无可行解。

---

## 7. 实际运行的测试及结果（Phase F）

新增测试：`tests/test_l2r_cvrp.py`，共 19 个测试，覆盖用户要求：

| 要求 | 对应测试 |
|---|---|
| CVRP100 成本向量维度 | `test_cvrp100_cost_vector_dimension_and_coordinate_shape` |
| 成本矩阵重建 | `test_cost_matrix_reconstruction_matches_edges` |
| Depot / Customer 索引 | `test_depot_and_customer_indexing_convention`、`test_nonzero_depot_index_is_consistent_in_data_and_environment` |
| Capacity Mask | `test_capacity_mask_and_insufficient_capacity` |
| 返回 Depot 后容量恢复 | `test_return_to_depot_restores_capacity_and_closes_route` |
| 客户重复访问拒绝 | `test_duplicate_customer_and_consecutive_depot_are_rejected` |
| 多车辆路线构造 | `test_multi_vehicle_route_construction_and_copies` |
| 单客户路线边计数 | `test_single_customer_route_uses_depot_edge_twice`、`test_multi_route_edge_counts_preserve_multiplicity` |
| 最大车辆数量限制 | `test_max_vehicle_limit_rejects_extra_route` |
| 原始成本目标值一致性 | `test_original_objective_equals_route_edge_sum_with_negative_costs`、`test_multi_route_edge_counts_preserve_multiplicity` |
| 非法输入/动作与防御性拷贝 | `test_cost_matrix_validation`、`test_demands_capacity_and_limit_validation`、`test_route_conversion_rejects_malformed_routes`、`test_route_conversion_rejects_missing_edges`、`test_environment_illegal_actions_and_incomplete_routes` |
| 一般成本 vs EDM | `test_general_costs_may_be_negative_but_edm_helper_refuses_to_clip` |
| 环境别名 | `test_environment_illegal...`/`test_environment_alias` |

实际运行命令与输出：

```powershell
cd C:\Users\spsye\PyEPO
& .\.venv\Scripts\python.exe -m pytest tests\test_l2r_cvrp.py -q
```

```text
................... [100%]
19 passed in 7.42s
```

完整 L2R 测试（包含全部已有 TSP/几何/集成/pipeline 回归）：

```powershell
& .\.venv\Scripts\python.exe -m pytest tests\test_l2r_geometry.py tests\test_l2r_integration.py tests\test_l2r_pipeline.py tests\test_l2r_tsp.py tests\test_l2r_bundled.py tests\test_l2r_cvrp.py -q
```

```text
........................................................................ [ 64%]
.......................................                                  [100%]
111 passed in 8.18s
```

其中：

- 原有 5 个测试文件共 92 个测试全部通过（TSP legacy 回归、MDS/Stress、真实预训练 checkpoint CVRP 适配、坐标恢复、集成等）；
- 新增 CVRP 基础测试 19 个全部通过；
- 没有运行但被标记通过的测试：无；
- 本次任务不需要 Gurobi、GPU 或额外大型依赖；所有测试均在本机 CPU 虚拟环境中实际运行。

---

## 8. 尚未解决的问题

1. **单客户路线与 PyEPO 二进制无向边可行域不兼容**：转换器能正确计数为 2，但 PyEPO CVRP 变量只能是 0/1，且容量/MTZ 公式隐含禁止单客户路线；尚未实现路线修复、合并或虚拟拆分算法。当前必须报告为不可行，不能裁剪。
2. **官方 L2R-CVRP 没有现成车辆数上限**：官方 `CVRPEnv` 可生成任意多路线；PyEPO 有 `num_vehicle` 限制。需在后续适配层审计、筛选或约束 L2R 输出，当前不重写官方环境。
3. **官方 L2R 的搜索目标是代理坐标欧氏距离**：即使输入任意预测成本矩阵，网络并不直接优化任意原始成本；当前保留了原始成本目标与代理限制说明，尚未解决成本→几何的精确性和最优性差距。
4. **Depot 重标**：参考数据/环境支持显式 `depot_index`，但 `L2R/inference.py` 及现有 `L2RVRPModel` 假定 depot 节点 0；若要接入非 0 depot，还需在适配层做节点重标，暂未实现。
5. **缺少官方 CVRPLIB 数据集文件**：当前仓库的 `L2R/dataset` 只有说明文件，本讲测试使用固定可复现的小规模合成实例和 CVRP100 维度构造；没有运行真实 CVRPLIB 基准实验。
6. **尚未将新的 `CVRPProblem`/参考环境接入完整的 PyEPO 求解/训练管线**：本次只完成数据模型、参考环境、转换器和审计；不涉及 SPO+ 训练集成、路线修复和网络改造。

---

## 9. 为 Lecture 13 保留的接口

- **数据模型**：`CVRPProblem` 的字段与只读属性 `num_nodes`、`num_edges`、`customer_nodes`、`edge_index`、`edges`、`cost_vector()`、`demand(node)`、`edm_distances()`、`routes_to_edge_vector(routes)`、`route_cost(routes)`；
- **参考环境**：`CVRPEnv` / `CVRPEnvironment` 的 `reset()`、`feasible_nodes()`、`step(node)`、`done()`、`get_routes()`、`get_state()` 及公开状态属性；`CVRPEnvironmentError`；
- **转换接口**：`routes_to_edge_vector(routes, edge_index)`，保留边使用次数；`CVRPProblem.route_cost` 用于原始成本目标；
- **现有求解接口**：`L2R/inference.py::L2RSolver.solve(coords, demands, capacity)`（真实官方 CVRP 推理）；`L2RVRPModel` / `solve_from_model` / `solve_pipeline`（PyEPO 兼容求解与严格可行域检查）；
- **几何接口**：`classical_mds`、`refine_stress`、`stress`、`stress_gradient`、`cost_to_coordinates`；
- **后续接入建议**：
  1. 用 `CVRPProblem.edge_index`/`cost_vector()` 与 `L2RVRPModel.setObj` 对接，保持边索引一致；
  2. 在 Lecture 13 中定义 `CVRPProblem → L2RSolver` 的适配函数，显式记录 depot 0 重标、一般成本→EDM/坐标转换与 L2R 输入归一化；
  3. 在 PyEPO 可行域检查前加入路线可行性分类：合法多路线、单客户路线、车辆超限、容量/访问错误分别报告；路线修复算法作为独立后续任务，不在本讲实现；
  4. 将 `CVRPEnv` 参考环境作为官方 L2R 输出的独立验证器；保留官方环境和网络不被替换。

---

## 10. 可审查的增量提交范围

本次增量仅包含：

1. `pkg/pyepo/model/l2r/cvrp.py`；
2. `pkg/pyepo/model/l2r/__init__.py` 的导出扩展；
3. `tests/test_l2r_cvrp.py`；
4. `.vscode/launch.json` 的测试列表更新；
5. 本报告 `CVRP_ENGINEERING_REPORT.md`。

不包含任何网络权重、官方 L2R 源码、TSP 实现删除或重写，可回滚到提交 `fa6d932`。
