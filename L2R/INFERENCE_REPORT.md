# L2R 独立 CVRP Solver — 实现与测试报告

日期：2026-12-16  
仓库：`C:\Users\spsye\L2R`（分支 `feature/cost-aware-cvrp`）  
解释器：`C:\Users\spsye\PyEPO\.venv\Scripts\python.exe`（Python 3.12.13，pytest 9.2.0）

## 1. 结果摘要

- 已新增独立推理封装 `inference.py`（类 `L2RSolver`），复用预训练 `pretrained/cvrp_best.pt`，不修改神经网络结构、训练流程、CVRP 数学模型或任何既有源码文件。
- 已新增 `test_inference.py`，全部使用真实神经网络推理（没有用随机假路线替代）。
- 实际运行结果：**11 passed in 4.17s**（Python 3.12.13 / pytest 9.2.0）。
- 关键结论：
  - 原始 L2R **可以产生单客户路线**。高需求构造实例（20 个客户需求均为 40、容量 50）上，实际推理得到 **20 条路线，其中 20 条为单客户路线**；两个普通 CVRP-20 实例如上分别得到 3 条和 2 条路线，单客户路线均为 0。单客户路线不是被模型/环境禁止的。
  - 当前 L2R 推理封装 **不能约束车辆（路线）数量**：`CVRPEnv` 与 `L2RSolver.solve` 均无车辆数上限/惩罚/掩码参数，路线数量仅由容量与模型决策间接决定。
  - 速度与距离一致性：普通 CVRP-20 实例原始坐标路径长度为 `573.655515`，L2R 归一化距离 `5.793125153` × 统一缩放 `99.023498` = `573.655516`，相对误差 `3.113e-09`。

新增文件：

| 文件 | 说明 |
|---|---|
| `C:\Users\spsye\L2R\inference.py` | 完整独立推理封装（`L2RSolver`） |
| `C:\Users\spsye\L2R\test_inference.py` | 完整 pytest 测试（真实推理） |
| `C:\Users\spsye\L2R\INFERENCE_REPORT.md` | 本报告 |

没有修改 `Tester.py`、`env/CVRPEnv.py`、`model/CVRPModel.py`，也没有修改 PyEPO；没有重新训练、没有引入新的大型依赖、没有 commit/push。

## 2. 模型与推理参数（来自实际源码与 checkpoint）

所有参数均从本地源码与权重文件核对，没有猜测：

| 参数 | 取值 | 依据 |
|---|---|---|
| `embedding_dim` | 128 | `args.py` 默认值；`checkpoint` 中 `embedding` 等权重形状 |
| `decoder_layer_num` | 6 | `args.py` 默认值；`checkpoint` 的 `layers_valid.*` |
| `ff_hidden_dim` | 512 | `args.py` 默认值；`checkpoint` 中 `W1` 形状 `(512, 128)` |
| `logit_clipping` | 10.0 | `args.py` 默认值 |
| `eval_type` | `greedy` | `args.py` / `test.py` 默认推理方式 |
| `lower_neighbors_num` | 50 | `test_config.py` 的 CVRP 配置 |
| `reduction_percentage` | 0.1 | `args.py` 默认值 |
| `sqrt_embedding_dim` | `128 ** 0.5` | `test.py` 第 73–80 行的 `model_params` 构造 |
| `model_params` 组装 | 同 `test.py` 第 73–80 行 | 加入 `device` 以支持 CPU/GPU 设备 |
| checkpoint 键 | `upper_model_state_dict`、`lower_model_state_dict` | `Tester.py` 第 54–56 行；实际文件顶层仅此两个键 |
| 权重总数 | 上层 49,794 + 下层 1,121,671 = 1,171,465 | 对实际 checkpoint 张量统计确认 |

其他源码依据：

- `Tester.py` 第 127–172 行：`_test_one_batch()` 中的 greedy rollout 逻辑；第 140、164 行存在无条件 CUDA 统计调用（`torch.cuda.reset_peak_memory_stats` / `max_memory_allocated`），因此封装**不调用** `Tester`，而是直接组装 env/model 并复刻 rollout。
- `env/CVRPEnv.py` 第 121–169 行：`load_problems()`；`validation_data` 分支在第 140–143 行读取三个字段：`depot_xy (batch, 1, 2)`、`node_xy (batch, problem, 2)`、`node_demand (batch, problem)`。第 159 行构造 `depot_demand` 时使用函数参数 `device`，所以封装显式传入 `device=self.device`。
- `env/CVRPEnv.py` 的 `step()` / `get_upper_input()` / `update_cur_scores()` / `get_lower_transformed_neighbors()`：上层评分、下层邻居变换、容量/访问掩码、最终奖励的原始实现；封装只调用这些接口，没有改写其逻辑。
- `Tester_Bench.py` 第 100–110 行：官方坐标归一化方式是先减每个坐标轴的最小值（平移，不改变几何关系），再除以 `max(xy_max - xy_min)`（x、y 两轴共用同一个正比例缩放系数）；如果范围为 0 则系数取 1。封装采用完全一致的归一化。
- `Tester_Bench.py` 第 93–98 行 / 官方随机数据生成：需求按容量归一化；封装使用 `demands / capacity` 并裁剪到 `[0, 1]`。
- `model/CVRPModel.py`：`CVRPUpperModel` / `CVRPLowerModel` 需要 `embedding_dim`、`sqrt_embedding_dim`、`logit_clipping`、`decoder_layer_num`、`ff_hidden_dim`、`eval_type`、`device`；第一次从 depot 出发时下层返回 CPU 上的全 0 张量，封装在 `env.step()` 前将其 `.to(self.device)`，避免设备不一致。

## 3. `inference.py` 实现说明

完整代码见 `C:\Users\spsye\L2R\inference.py`。核心接口：

```python
class L2RSolver:
    def __init__(self, checkpoint_path, device="cpu"): ...
    def solve(self, coords, demands, capacity): ...
```

实现要点：

1. **一次性加载**：`__init__` 中构建 `CVRPUpperModel` / `CVRPLowerModel`，以 `torch.load(..., map_location=self.device, weights_only=True)` 读取 checkpoint 一次，加载两个 state dict，并设置 `eval()`。`solve()` 不会再次读取 checkpoint（有测试通过 monkeypatch `torch.load` 验证）。
2. **输入约定与检查**：
   - `coords`：shape `(N, 2)`，节点 0 为仓库；要求 `N >= 2`（至少一个客户）且所有坐标有限。
   - `demands`：shape `(N-1,)`，所有需求有限且非负。
   - `capacity`：有限正标量；每个需求必须 `<= capacity`。
   - 非法输入抛出带明确原因说明的 `ValueError`，不会让环境在非法掩码下运行。
3. **坐标与需求归一化**：
   - `xy_min = coords.min(axis=0)`；`scale = max(xy_max - xy_min)`；`normalized_xy = (coords - xy_min) / scale`；仅使用一个统一的正比例系数和一个平移向量，不分别缩放 x、y 两轴。所有点重合时取 `scale = 1.0`。
   - `normalized_demands = clip(demands / capacity, 0, 1)`。
4. **通过 `validation_data` 传入自定义实例**：构造 `depot_xy (1, 1, 2)`、`node_xy (1, n, 2)`、`node_demand (1, n)` 的 float32 张量，调用 `env.load_problems(batch_size=1, problem_size=n, validation_data=..., device=self.device)`；每个实例求解前都重置环境状态，因此同一个 Solver 可以连续求解不同实例和不同规模。
5. **推理模式**：模型 `eval()`，使用 `torch.no_grad()`，不创建计算图；不使用日志、`tqdm`、数据集评测或无条件 CUDA 统计。
6. **rollout 逻辑**：与 `Tester._test_one_batch()` 一致：
   - `upper_model.pre_forward(reset_state=...)`；
   - 循环：非起点时取上层输入、上层评分并调用 `update_cur_scores()`；再取下层变换后的邻居输入、由下层模型选择节点；调用 `env.step()`。
   - 起点由下层模型返回 depot 0；完成状态由环境判断。
7. **步数上限**：`max_steps = 2 * num_customers + 2`。合法 rollout 的理论最坏步数为 `1 + 2n`（首次 depot + n 个客户 + 每条路线结束时 depot），上限额外留 2 步保护；超过即抛出 `RuntimeError`，避免异常情况死循环。
8. **路线提取**：从 `env.selected_node_list` 取出实际访问序列；序列必须以 0 开始、以 0 结束；要求每个客户 `1..n` 恰好访问一次；按 0 切分成多条路线并丢弃切分用的起点占位，得到形如 `[[0, 1, 3, 0], [0, 2, 4, 0]]` 的 Python `list[list[int]]`。空路线、缺客户、重复客户、错误终点都会抛出 `RuntimeError`。推理得到的距离奖励也会做有限性/非负检查。
9. **诊断属性**：`last_routes`、`last_selected_sequence`、`last_normalized_distance`（环境归一化坐标下的几何距离，即 `-reward` 的正值）、`last_coordinate_scale`、`last_coordinate_offset`。原坐标距离 = `last_normalized_distance * last_coordinate_scale`。

未修改的边界：

- 没有改变模型评分/选择规则、没有增加车辆数约束、没有后处理路线（不会删除或拆分单客户路线）。
- 没有把 L2R 接入 PyEPO 或训练流程；本阶段只做独立推理封装。

## 4. `test_inference.py` 测试设计与覆盖

完整代码见 `C:\Users\spsye\L2R\test_inference.py`。测试实例全部由确定性 NumPy RNG 生成，并真实调用 `L2RSolver.solve()`：

- 实例 A：`seed=7`，CVRP-20（20 客户 + 仓库），坐标在 `[100, 200]`（远离原点的平移），需求为 1..9 的整数，容量 50。
- 实例 B：`seed=2026`，CVRP-20，坐标在 `[-40, 60]`，容量 50。
- 实例 C：`seed=11`，CVRP-20，**所有客户需求 = 40**，容量 50（任意两条客户需求之和 80 > 50，因此每条路线只能服务一个客户）。
- 小实例：`seed=99`，8 个客户，坐标在 `[0, 1]`，容量 50，用于验证同一 Solver 切换问题规模。

覆盖的任务要求：

| 测试函数 | 验证内容 |
|---|---|
| `test_cvrp20_inference_returns_routes` | 自定义 CVRP-20 真实推理成功，返回非空路线结构 |
| `test_each_customer_visited_exactly_once` | 1..20 每个客户恰好出现一次 |
| `test_routes_start_and_end_at_depot` | 每条路线从 0 开始、0 结束，无空路线，内部无 depot |
| `test_route_load_within_capacity` | 每条路线客户需求之和不超过容量 |
| `test_route_length_from_original_coordinates` | 直接基于原始坐标独立累加路径长度 |
| `test_l2r_distance_matches_scaled_original_length` | 核对缩放系数/平移量，并验证 `raw_length ≈ L2R 归一化距离 × scale` |
| `test_same_solver_consecutively_solves_two_instances` | 同一个 Solver 连续求解 A、B，两者都满足结构与容量约束，且第二次状态正确更新 |
| `test_high_demand_single_customer_routes_and_vehicle_count` | 记录并验证单客户路线/车辆数量：高需求 CVRP-20 上 20 辆车、20 条单客户路线 |
| `test_solver_reuses_environment_across_problem_sizes` | CVRP-20 后切换 CVRP-8，环境复用正常 |
| `test_input_validation_rejects_invalid_data` | 错误 shape、无客户、需求长度不符、容量为 0/负/非标量、负需求、需求超容量、NaN/Inf 均抛出 `ValueError`；失败后仍可正常求解 |
| `test_model_is_loaded_only_during_initialization` | monkeypatch `torch.load` 使其抛错后仍能 `solve()`，证明推理阶段不重新加载 checkpoint |

## 5. 实际运行命令与结果

在 PowerShell 中运行（使用统一虚拟环境的 Python，不触发系统 Python）：

```powershell
Set-Location 'C:\Users\spsye\L2R'
& 'C:\Users\spsye\PyEPO\.venv\Scripts\python.exe' -m pytest test_inference.py -v -s -p no:cacheprovider
```

实际输出（节选关键行）：

```text
platform win32 -- Python 3.12.13, pytest-9.2.0, pluggy-1.7.0
rootdir: C:\Users\spsye\L2R
collected 11 items

test_inference.py::test_cvrp20_inference_returns_routes
CVRP-20 normal instance: vehicle_count=3, single_customer_routes=0
PASSED
test_inference.py::test_each_customer_visited_exactly_once PASSED
test_inference.py::test_routes_start_and_end_at_depot PASSED
test_inference.py::test_route_load_within_capacity PASSED
test_inference.py::test_route_length_from_original_coordinates
CVRP-20 raw route length (original coordinates) = 573.655515
PASSED
test_inference.py::test_l2r_distance_matches_scaled_original_length
L2R normalized distance = 5.793125153; scale = 99.023498;
L2R original units = 573.655516; raw original units = 573.655515;
relative difference = 3.113e-09
PASSED
test_inference.py::test_same_solver_consecutively_solves_two_instances
First instance: vehicle_count=3, single_customer_routes=0
Second instance (same solver): vehicle_count=2, single_customer_routes=0
PASSED
test_inference.py::test_high_demand_single_customer_routes_and_vehicle_count
Normal CVRP-20: vehicle_count=3, single_customer_routes=0
High-demand CVRP-20 (all demands=40, capacity=50): vehicle_count=20, single_customer_routes=20
PASSED
test_inference.py::test_solver_reuses_environment_across_problem_sizes PASSED
test_inference.py::test_input_validation_rejects_invalid_data PASSED
test_inference.py::test_model_is_loaded_only_during_initialization PASSED

============================= 11 passed in 4.17s ==============================
```

## 6. 单客户路线与车辆数量约束（专项说明）

### 6.1 原始 L2R 是否产生单客户路线？

**会（可以产生）。**

- 环境机制上，只要当前不在 depot，depot 节点始终可选；没有“每条路线至少访问 N 个客户”的约束，也没有禁止服务完一个客户就返回 depot。因此路线 `[0, c, 0]` 是合法结构。
- 实际神经网络推理已验证：
  - 普通 CVRP-20 实例 A：3 条路线，其中 0 条单客户路线。
  - 普通 CVRP-20 实例 B：2 条路线，其中 0 条单客户路线。
  - 高需求 CVRP-20 实例 C（每个需求 40、容量 50）：20 条路线，**20 条全部是单客户路线**。这是容量可行性强制产生的结果（任意两个客户无法同车），L2R 正常完成推理并返回这些路线，没有删除、合并或特殊处理。
- 本阶段按任务要求**保留**单客户路线，不对其做后处理。

### 6.2 是否能够约束车辆数量？

**当前实现不能。**

- `CVRPEnv` 的 `load_problems()` / `reset()` / `step()` / 掩码逻辑没有 `num_vehicles` 参数，没有路线数上限、没有车辆使用惩罚项、没有“达到车辆数上限后禁止离开 depot”的掩码。
- 任务要求的接口 `solve(coords, demands, capacity)` 只接收坐标、需求和容量；`inference.py` 也没有额外车辆数参数。
- 车辆数量目前是推理结果：普通实例 A 为 3 辆、B 为 2 辆，高需求实例 C 为 20 辆。模型优化目标是路径长度（归一化几何距离），不是车辆数；因此不能保证路线数等于/不超过某个给定值。
- 若要支持车辆数量约束，需要改动环境掩码/解码或增加后处理/约束逻辑（例如固定车队的容量-车辆联合约束），这超出本次“不修改环境/模型/数学建模、只做最小封装”的范围，且可能改变模型决策，需在后续阶段单独立项验证。

## 7. 尚未解决的问题与限制

1. **车辆数量不可控**（见第 6.2 节）：无法传入车辆数上限或固定车队规模。
2. **仅支持 greedy 解码与单实例**：`batch_size=1`；没有 sampling/beam search/多实例批量并行。`L2RSolver` 是有状态对象，非线程安全/不可重入并发调用。
3. **仅验证 CPU 路径**：当前环境按 CPU 推理完成任务；`device="cuda"` 代码路径已保留设备处理（包括首次下层输出 `.to(device)`），但未在 GPU 上实测。
4. **无最优性保证**：结果为预训练 L2R checkpoint 在自定义实例上的 greedy 推理路线，非精确求解；正常 CVRP-20 的路线数/单客户路线数取决于模型输出与容量条件。
5. **输入限制**：要求 `N >= 2`（至少一个客户）；每个需求不得超过容量（不做拆单/多车分拆）；`demands` 为非负有限值。`N = 1`（只有仓库）与空需求未支持。
6. **尚未连接 PyEPO / Decision-Focused Learning**：本次仅实现独立 L2R CVRP Solver，封装未接入 `pyepo.model.l2r`/`demo_l2r.py`，也未涉及成本感知训练；这属于后续阶段。
7. **既有 L2R `Tester.py` 的 CUDA 统计问题未修改**：封装通过绕开 `Tester` 解决 CPU 推理问题，原文件保持原样；如果后续直接运行 `Tester.py` 的 CVRP 评测，仍需处理其无条件 CUDA 调用。
