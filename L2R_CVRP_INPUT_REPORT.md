# Lecture 13：L2R × PyEPO CVRP Input Adapter 与输入表示验证报告

## 1. 结论摘要

本讲完成了 CVRP Input Adapter：把“包含 Depot 的代理坐标 + 客户需求 + 车辆容量”转换为官方 L2R-CVRP `CVRPEnv.load_problems(..., validation_data=...)` 所需的三个张量，并在真实预训练 checkpoint 上验证了官方 Upper / Lower Model 的输入组织、需求归一化、局部归一化、相对需求与 padding/mask 行为。

- 新增 36 个测试，全部通过。
- 连同已有 TSP、CVRP、geometry、pipeline、bundled 测试，共 **147 passed**。
- 官方 L2R 的 Upper/Lower 网络结构和权重**未修改**；`AAFM`、`Self-Attention`、`Distance Bias`、候选筛选策略和 PyEPO SPO+ 训练流程均未改动。
- 本讲验证的是**输入表示与结构正确性**，不是 L2R 求解质量、训练效果或 CVRP 可行域修复。

## 2. 官方 L2R 版本与运行环境

- 官方 L2R 源码：`C:\Users\spsye\L2R`
  - commit：`bdb1af02cf001cbe4b6057155fcc4e4c66a42e0e`
  - commit 标题：`Merge pull request #2 from CIAM-Group/fix/cvrp-padding-and-env-assertions`
- 仓库内置副本：`C:\Users\spsye\PyEPO\L2R`，以下关键文件与外部官方副本 SHA-256 一致：
  - `model/CVRPModel.py`
  - `env/CVRPEnv.py`
  - `model/TSPModel.py`
  - `inference.py`
  - `test_config.py`
- 预训练权重：`L2R/pretrained/cvrp_best.pt`（4,715,347 字节），以 `weights_only=True` 加载；本次测试加载的是真实预训练 checkpoint，没有用随机初始化模型冒充预训练模型。
- 环境：Python 3.12.13、PyEPO 2.2.7（本地可编辑安装）、Torch 2.15.0+cpu、NumPy 2.5.5、SciPy 1.18.1；设备为 CPU。

## 3. 现有模块复用与实际修改文件

### 3.1 复用

- 复用已有 L2R 官方 `CVRPEnv`、`CVRPUpperModel`、`CVRPLowerModel` 与 `L2RSolver` 加载器，没有重写网络、搜索或 Environment。
- 复用已有的 `cost_to_coordinates` / MDS / Stress 管线（`geometry.py`、`mds.py`、`pipeline.py` 的其他部分未改）。
- `pipeline.py` 的 `adapt_l2r_input()` 原先内联了全局坐标归一化和需求归一化；本讲提取到通用模块并改为调用它，避免 TSP/CVRP 两套输入适配重复实现同一转换。

### 3.2 实际修改

| 文件 | 状态 | 内容 |
|---|---|---|
| `pkg/pyepo/model/l2r/cvrp_input.py` | 新增 | `GlobalNormalization`、`NormalizedDemands`、`CVRPInput`、`normalize_global_coordinates` / `normalize_coordinates`、`normalize_demands`、`prepare_cvrp_input` |
| `pkg/pyepo/model/l2r/__init__.py` | 修改 | 导出上述 adapter 接口 |
| `pkg/pyepo/model/l2r/pipeline.py` | 修改 | `adapt_l2r_input()` 复用新的坐标与需求归一化 helper；保留原 `L2RInput` 返回结构 |
| `tests/test_l2r_cvrp_input.py` | 新增 | 36 个 adapter、官方 Environment/Model 结构与动态行为测试 |
| `.vscode/launch.json` | 修改 | `L2R: Run All Tests` 增加新测试文件 |

没有修改官方 L2R 的源码、权重、模型参数或 PyEPO 的 SPO+ 实现；没有新增依赖。

## 4. Phase A：全局坐标归一化

接口：

```python
normalization = normalize_global_coordinates(coords)
# 等价短名：normalize_coordinates(coords)

normalization.coordinates            # 原始坐标的独立 float64 副本，形状 (N, 2)
normalization.normalized_coordinates # 归一化坐标，形状 (N, 2)
normalization.offset                 # 每个轴的平移量，形状 (2,)
normalization.scale                  # 两个轴共用的唯一尺度
normalization.degenerate             # 是否所有点坐标相同
```

定义：

\[
o = (\min_i x_i,\ \min_i y_i),\qquad
s = \max\bigl(\max_i x_i-\min_i x_i,\ \max_i y_i-\min_i y_i\bigr)
\]

\[
X_{\text{global}} = \frac{X - o}{s}
\]

要点：

- 输入必须是有限实数、形状 `(N, 2)` 且 `N >= 2`；输入为非数值/复数/NaN/Inf/错误形状时抛出 `ValueError`。
- Depot 包含在坐标矩阵的第 0 行中，与其他节点使用**同一**平移和**同一**尺度；不强制归一化后 Depot 位于原点。
- 不对 x、y 分别缩放，因此节点顺序、距离比例和夹角关系保持不变。
- 支持负坐标；当所有坐标相同时 `scale` 取官方 `data_transform` 的同类约定 `1.0`，`degenerate=True`，输出全零且有限。
- 不修改输入数组；`GlobalNormalization.coordinates` 为独立副本。
- 该归一化只作用于 L2R 的**代理坐标**，不会覆盖或替换原始成本矩阵。

新增测试覆盖：统一尺度与平移、距离比例/夹角不变性、负坐标、退化坐标、非法输入。

## 5. Phase B：Demand 与 Capacity 归一化

接口：

```python
normalized = normalize_demands(demands, capacity, include_depot=False)
normalized.normalized_demands  # demands / capacity
normalized.raw_demands          # 原始需求副本
normalized.capacity
normalized.include_depot
```

规则与边界：

- `capacity` 必须为有限的严格正标量；拒绝布尔值、数组、NaN/Inf、0 和负数。
- `demands` 必须是一维实数数组，拒绝 NaN/Inf、负数，以及**超过车辆容量**的客户需求；不做静默截断。
- 默认 `include_depot=False`，此时数组只有客户，形状应等于 `num_customers`。
- `include_depot=True` 时数组必须包含 Depot 首位，且 Depot 需求必须为 0；两种约定由显式参数和返回标签区分，不从数组长度猜测。
- 归一化数组使用 `NormalizedDemands` 标记对象返回，并携带原始需求、容量和 Depot 约定。把该对象再次传给 `normalize_demands()` 会抛出 `ValueError`，从而防止同一需求被重复除以 capacity。
- Adapter 中不会计算 `demand / current_load` 这种动态相对需求；它由官方 Lower Model 在执行过程中按实时 Load 计算。
- 原始客户需求和容量保存在 `CVRPInput` 的元数据中（`raw_demands`、`customer_demands`、`capacity`），供最终路线可行性检查使用。

## 6. Phase C：CVRP Input Adapter

接口：

```python
from pyepo.model.l2r import prepare_cvrp_input

adapted = prepare_cvrp_input(coords, demands, capacity, device="cpu")
env.load_problems(
    batch_size=1,
    problem_size=num_customers,
    validation_data=adapted,
    device=device,
)
```

输入约定：

- `coords` 形状 `(num_customers + 1, 2)`，第 0 行为 Depot，后续为客户端；节点索引顺序不变。
- `demands` 默认形状 `(num_customers,)`；若传入含 Depot 的数组，则需 `include_depot=True` 且首位为 0。
- 也接受由 `normalize_demands()` 返回的 `NormalizedDemands` 对象；此时复用其归一化结果，并检查 `capacity` / `include_depot` 与原标签一致，避免重复归一化。
- 需求长度与坐标节点数不一致时抛出 `ValueError`。

返回的 `CVRPInput` 本身是 `dict` 的一个子类，恰好包含官方 `validation_data` 所需的三个键：

```text
depot_xy:    (1, 1, 2)      # 归一化后的 Depot 坐标
node_xy:     (1, N, 2)      # 归一化后的客户坐标
node_demand: (1, N)         # normalized_demands = demands / capacity
```

其中 `N = num_customers`；所有张量为连续 `float32`、位于指定 `device` 上，`node_demand` 不包含 Depot。以 CVRP100、Batch Size 为 1 为例：

```text
depot_xy:    (1, 1, 2)
node_xy:     (1, 100, 2)
node_demand: (1, 100)
```

`CVRPInput` 的额外属性（不属于 mapping 的三个键）保留转换来源：

- `coordinates`、`normalized_coordinates`、`xy_offset`、`xy_scale`、`degenerate`
- `normalized_demands`
- `raw_demands`、`customer_demands`、`capacity`、`include_depot`、`device`

已验证 `validation_data=adapted` 能直接通过官方 `CVRPEnv.load_problems()`，并得到：

```text
env.depot_node_xy:       (1, 101, 2)
env.depot_node_demand:   (1, 101)   # 第 0 位 Depot 需求为 0
reset_state.node_xy:     (1, 100, 2)
reset_state.node_demand: (1, 100)
```

实际验证使用负坐标/非零偏移的实例，确认归一化后 Depot 不强制在原点，Depot 与客户拆分正确；`coords`、`demands` 以及用于评价的原始成本矩阵在 adapter 调用前后保持不变。

## 7. Phase D：官方 Upper Model 输入与 Embedding 验证

### 7.1 源码静态分析

官方 `L2R/model/CVRPModel.py` 的 `CVRPUpperModel`：

1. `pre_forward()` 把客户坐标与容量归一化需求拼接成 `(x, y, demand)`，Depot 使用 `(xp, yp, 0)`；因此全局特征形状为 `(batch, num_customers + 1, 3)`。
2. `self.embedding = nn.Linear(3, embedding_dim)` 对所有节点（包含 Depot）做一次线性映射，输出 `(batch, num_customers + 1, embedding_dim)`。
3. `pre_forward()` 在推理前计算并缓存：
   - `self.k`、`self.v`：全节点 Key / Value，形状 `(batch, num_customers + 1, embedding_dim)`；
   - `self.single_head_key`：用于兼容性打分的单头 Key。
4. `forward(state)`：
   - 取当前节点 `encoded_last_node` 形状 `(batch, 1, embedding_dim)`；
   - 与实时 Load 标量拼接，得到 `(batch, 1, embedding_dim + 1)`，再经 `Wq_last` 投影为 `(batch, 1, embedding_dim)` 的 Query；
   - 从缓存的 `k/v` 按 `upper_unvisited_index` 取出候选子集后执行 AAFM（Adaptation-Free Attention Mechanism）兼容性打分；本讲未修改这一机制。

### 7.2 实际 Shape Trace（真实 `cvrp_best.pt`，N=100，B=1，D=128）

通过 forward hook 与独立 trace 得到：

| 量 | 形状 |
|---|---|
| `reset_state.node_xy` / `node_demand` | `(1, 100, 2)` / `(1, 100)` |
| `env.depot_node_xy` / `depot_node_demand` | `(1, 101, 2)` / `(1, 101)` |
| Global features（`embedding` 输入） | `(1, 101, 3)` |
| Upper embedding 输出 / `encoded_nodes` | `(1, 101, 128)` |
| Cached K | `(1, 101, 128)` |
| Cached V | `(1, 101, 128)` |
| `upper_unvisited_index`（离开 Depot 后第一个决策步） | `(1, 90)` |
| `upper_cur_dist` | `(1, 1, 90)` |
| Dynamic Q input（`Wq_last` 输入） | `(1, 1, 129)` |
| Dynamic Q（`Wq_last` 输出） | `(1, 1, 128)` |
| `upper_scores` | `(1, 101)`；只对未访问合法候选打分 |
| `true_selected` | `(1,)` |

说明：候选集合中 `90 = 100` 个客户减去 `reduction_percentage=0.1` 静态筛掉的最远 10 个客户（Depot 已被 mask）。这是官方 Environment 的既有静态筛选行为，本讲没有修改；Lower 的候选数量还受 `lower_neighbors_num` 与剩余可用节点数共同约束。

测试同时验证：`embedding` 的输入最后一维中，Depot 位置为 0 需求；客户位置与 `(node_xy, node_demand)` 拼接一致；`grad`/权重未参与更新。

## 8. Phase E：官方 Lower Model 输入、局部归一化与动态 Load

### 8.1 实际 Shape Trace（k=20，B=1，D=128）

在把 `lower_neighbors_num=20` 传给官方 `CVRPEnv` 后，真实 trace 为：

| 量 | 形状 |
|---|---|
| `lower_xy`（Depot token + Current token + k 个候选） | `(1, 22, 2)` |
| `lower_embedding` 输入 / 输出 | `(1, 22, 2)` / `(1, 22, 128)` |
| `W_load` 输入 / 输出 | `(1, 1, 1)` / `(1, 1, 128)` |
| `W_demand` 输入 / 输出 | `(1, 20, 1)` / `(1, 20, 128)` |
| `lower_demand` | `(1, 20, 1)` |
| `lower_pairwise_dist` | `(1, 22, 22)` |
| `lower_cur_ninf_mask` | `(1, 1, 22)`（前两位为上下文 token；后 20 位为候选 mask） |
| `neighbors_num_list` | `(1,)`；该实例为 20 |
| `lower_selected` | `(1,)` |

在 greedy 解码下，官方 `select_next_node(..., decoding_strategy="greedy")` 返回的第二个输出是 `None`；测试中在需要检查概率的零 Load 保护用例临时切换到 `sampling`，得到有限概率后恢复 greedy。本讲未修改该官方行为。

### 8.2 Token 组织与 Depot 的双重身份

- token 0：`reset_state.depot_xy`，是**第一个 Depot 上下文 token**。
- token 1：当前节点 `cur_xy`（动态更新）。
- token 2..：按 `lower_neighbors_index` 顺序排列的候选节点（含 padding 槽位）。

`CVRPEnv.load_problems` 中 Depot 独立保存为 `depot_xy`，客户为 `node_xy`，随后拼接为 `depot_node_xy`；当路线离开 Depot 后，Depot 重新成为合法返回动作时：

- token 0 仍是初始 Depot 上下文；
- 候选列表里可以出现 Depot 候选动作（索引 0），其需求为 0、mask 允许；
- 测试 `test_depot_context_token_and_depot_candidate_action_are_distinct` 在步进一个客户后实际观察到 Depot 出现在 `lower_neighbors_index` 中，并验证其 `lower_demand=0`、候选 mask 未屏蔽，且与上下文 token 的位置语义不同。

### 8.3 局部归一化、Clip 与局部距离

官方 `CVRPEnv.data_transform()`：

- 只对 `tokens[1:]`（当前节点 + 候选节点）计算每轴 min/max 和统一尺度 `ratio = max(x_span, y_span)`，`ratio == 0` 时取 1；
- 对包含 token 0 在内的全部 token 应用同一平移与尺度，再 `clip(..., 0, 1)`；
- 因此 Depot 上下文 token 不参与范围计算，但可能被 clip，进而影响它以 token 0 身份参与的局部距离与注意力；
- 局部成对距离使用归一化后的 `lower_xy` 重新通过 `torch.cdist` 计算，而不是复用全局距离矩阵；测试逐元素比较了 `lower_pairwise_dist` 与 `cdist(lower_xy, lower_xy)`。

实际验证的样例：输入 `[[10,10],[1,2],[2,4],[1.5,3],[2,2]]` 时，范围来自后四个 token（min=(1,2), max=(2,4), ratio=2），token 0 被 clip 到 `(1,1)`，其余归一化为 `[0,0]`、`[0.5,1]`、`[0.25,0.5]`、`[0.5,0]`。

### 8.4 相对需求、剩余容量与零 Load 保护

官方 Lower Model 的计算为：

\[
\tilde d_j = \frac{d_j}{\text{load}} = \frac{\text{归一化需求}_j}{\text{剩余容量比例}}
\]

再经 `torch.clip(..., 0, 1)` 后送入 `W_demand`。本讲验证：

- 出发后 load=1；选择归一化需求 0.05 的客户后，load 变为 0.95；同一个候选的相对需求随之上升，与 `clip(lower_demand / state.load, 0, 1)` 一致。
- 官方代码在计算前执行 `load[load == 0] = 1`。测试手工将 state 的 load 置零并运行真实 Lower Model：`W_load` 输入确实为全 1，`W_demand` 输入为 `clip(lower_demand, 0, 1)`，采样得到的所选节点概率有限。
- 以上属于官方代码实际执行结果，测试没有修改模型。

### 8.5 Padding、Mask 与候选索引

- `neighbors_num_list = min(cur_valid_num, lower_neighbors_num)`；实际候选数不是固定 20。Padding 槽位用当前节点坐标占位、需求补零、候选 mask 置为 `-inf`；`lower_cur_ninf_mask` 在候选前补两个 `0` 作为 Depot/Current 上下文槽位。
- Batch=2 实测：batch 内两个实例的候选数分别为 `[7, 5]`，`lower_xy` 为 `(2, 9, 2)`，`lower_demand` 为 `(2, 7, 1)`，`lower_pairwise_dist` 为 `(2, 9, 9)`；第二个实例末尾两槽位需求为 0、mask 为 `-inf`、索引占位为当前节点 2；有效候选计数与 `neighbors_num_list` 一致；Lower embedding 输出 `(2, 9, 128)`。
- 测试同时核对 `lower_neighbors_index` 与 `lower_cur_ninf_mask` 的对应关系，确认没有把被屏蔽的 padding 当作合法动作。

## 9. 测试与运行命令

### 9.1 命令

```powershell
cd C:\Users\spsye\PyEPO
& .\.venv\Scripts\python.exe -m pytest tests\test_l2r_cvrp_input.py -q
& .\.venv\Scripts\python.exe -m pytest tests\test_l2r_geometry.py tests\test_l2r_integration.py tests\test_l2r_pipeline.py tests\test_l2r_tsp.py tests\test_l2r_bundled.py tests\test_l2r_cvrp.py tests\test_l2r_cvrp_input.py -q
```

### 9.2 结果

```text
tests/test_l2r_cvrp_input.py: 36 passed in 6.55s
Full L2R suite:              147 passed in 8.93s
```

### 9.3 测试覆盖对应

| 验收项 | 对应测试 |
|---|---|
| 1. CVRP100 输入维度 | `test_cvrp100_adapter_dimensions_and_original_inputs_are_preserved` |
| 2. Depot/Customer 拆分 | `test_adapter_depot_customer_split_with_depot_included_negative_coords`、`test_prepared_input_passes_official_cvrp_env_validation_data` |
| 3. 距离比例与角度不变性 | `test_global_normalization_preserves_distance_ratios_and_angles` |
| 4. 负坐标归一化 | `test_global_normalization_uses_one_uniform_scale_and_is_private`、adapter 负坐标用例 |
| 5. 退化坐标 | `test_global_normalization_degenerate_all_same_coordinates_is_finite` |
| 6. Demand 归一化 | `test_demand_normalization_customer_only_and_with_depot_are_distinct` |
| 7. 非法需求拒绝 | `test_demand_normalization_rejects_invalid_inputs`（12 个参数化用例） |
| 8. Device/dtype 一致性 | `test_adapter_accepts_device_and_rejects_invalid_device`、CVRP100 用例 |
| 9. Upper embedding shape | `test_upper_embedding_and_projection_shape_trace_with_real_checkpoint` |
| 10. Lower embedding shape | `test_lower_embedding_shape_and_depot_current_candidate_organization` |
| 11. 动态 Load 相对需求变化 | `test_dynamic_load_changes_lower_relative_demand`、`test_lower_zero_load_uses_ones_guard_and_produces_finite_values` |
| 12. Padding/Mask 一致性 | `test_batch_padding_and_mask_are_consistent_in_official_environment` |
| 13. 原始成本矩阵不变 | CVRP100 adapter 用例（调用前后 `coords`、`demands`、`cost_matrix` 比较） |
| 14. TSP/CVRP 回归 | 全部 7 个测试文件：147 passed |

此外，测试还验证了二次归一化拒绝、Depot 包含约定与标签一致性、官方 Environment 直接接受 adapter 输出、Depot 上下文 vs Depot 候选动作、局部归一化范围与 clip、局部距离重算、零 Load 保护。

## 10. 验证分类

### 10.1 实际运行验证

- 纯 NumPy adapter 的数值/异常行为。
- 官方 `CVRPEnv.load_problems(validation_data=adapter)` 的加载与 `reset_state`。
- 使用真实 `cvrp_best.pt` 的 `CVRPUpperModel` / `CVRPLowerModel` forward；forward hook 捕获到了上述 shape trace。
- 动态 Load 改变相对需求、零 Load 保护、Batch=2 padding/mask、Depot 候选动作。
- 全部 147 个 L2R 回归测试。

### 10.2 源码静态分析（本讲未改动）

- `CVRPUpperModel` 的特征拼接、`Linear(3, D)`、Key/Value 缓存和 `Wq_last` 投影逻辑。
- `CVRPLowerModel` 的三类 token、`W_load` / `W_demand` / 相对需求 / `cdist` / NaN 回退与 greedy 返回 `None` 概率。
- `CVRPEnv` 的静态筛选、mask、padding 占位、首步 CPU 返回等行为。

### 10.3 理论预期（未作为实验结论）

- 全局统一尺度归一化保持成对欧氏距离的比例和夹角；不改变节点的相对几何结构。
- 容量归一化只改变需求的数值尺度，不改变容量约束的可行性判断。
- 归一化后的距离和需求只是 L2R 的代理输入；最终路线评价必须回到原始成本矩阵/原始成本向量，且 L2R 仍是近似求解器。

## 11. 未解决问题与限制

1. **不是求解质量验证**：本讲只验证输入适配和模型内部输入/embedding 形状与行为；没有用 SPO+ 或新数据训练模型，也没有声称 L2R 达到最优。
2. **GPU 未验证**：环境为 CPU；`prepare_cvrp_input` 支持指定 device 并拒绝不可用的 CUDA，但 CUDA 路径未在实际 GPU 上执行。Tensor 生产 dtype 为 float32。
3. **官方首步行为**：`CVRPLowerModel` 首步（`current_node is None`）返回的 `true_selected`/`prob` 是 CPU 张量；现有官方推理包装器需要在调用侧移动到设备。这是上游源码行为，本讲未修改。
4. **候选数动态变化**：`k` 不固定为 20；20 只是将 `lower_neighbors_num` 设为 20 时本实例的 trace。Padding 与 mask 已按动态数量验证。
5. **相对需求由 Lower Model 计算**：Adapter 不提前写入动态相对需求；若 Lecture 14 的组件需要相对需求，应读取官方 Environment/模型生成的状态或继续复用这段逻辑，而不是在 adapter 中重复实现。
6. **原始成本保留**：`CVRPInput` 保存的是代理坐标、需求与容量；原始成本矩阵不存储于该 adapter 中，调用侧应保留原成本矩阵并在最终评价时使用。

## 12. 可供 Lecture 14 使用的接口

- 全局坐标：`normalize_global_coordinates(coords)` → `GlobalNormalization`（`.normalized_coordinates`、`.offset`、`.scale`、`.degenerate`）。
- 需求：`normalize_demands(demands, capacity, include_depot=...)` → `NormalizedDemands`（`.normalized_demands`、`.raw_demands`、`.capacity`、`.include_depot`）。
- 完整输入：`prepare_cvrp_input(coords, demands, capacity, device, include_depot=...)` → `CVRPInput`，可直接作为官方 `validation_data`，也可通过属性取得归一化后客户坐标、原始客户需求和容量。
- 官方 Environment 暴露给后续 Attention/Distance Bias 改造的状态：`depot_node_xy`、`depot_node_demand`、`reset_state`、`Step_State.lower_xy`、`lower_demand`、`lower_pairwise_dist`、`lower_cur_ninf_mask`、`lower_neighbors_index`、`neighbors_num_list`、`upper_cur_dist` 等。
- 本讲没有修改 AAFM、Self-Attention 或 Distance Bias；Lecture 14 可在现有 token/embedding/相对需求/局部距离接口之上继续实现。

## 13. 复现最小示例

```python
import numpy as np
import torch

from pyepo.model.l2r import prepare_cvrp_input

coords = np.array([[-2.0, 1.0], [0.0, 0.0], [3.0, 0.0], [1.0, 4.0]])
demands = np.array([5.0, 10.0, 15.0])
capacity = 50.0

adapted = prepare_cvrp_input(coords, demands, capacity, device="cpu")
print(adapted["depot_xy"].shape)    # (1, 1, 2)
print(adapted["node_xy"].shape)     # (1, 3, 2)
print(adapted["node_demand"])       # (1, 3): [0.1, 0.2, 0.3]
print(adapted.raw_demands)          # [5. 10. 15.]
```

本报告所述修改不改变原 PyEPO VRP 可行域；本轮代码与报告按仓库既有流程提交到你的 PyEPO fork。
