# Lecture 14：L2R-CVRP Upper Model 机制验证报告

日期：2026-12-16  
范围：L2R × PyEPO CVRP 适配工程；不修改 L2R 原生 Upper / Lower / Attention / Distance Bias，不修改 checkpoint，不改变候选筛选策略。

## 0. 交付摘要

本次新增了默认可关闭的 Upper Model 调试追踪、基于特征维度的稳定 Softmax 数学参考实现、候选集合记录，以及不参与推理的成本—代理距离诊断接口。使用真实的 `cvrp_best.pt` 完成了 110 个解码步骤的追踪验证。

新增文件：

- `pkg/pyepo/model/l2r/upper_trace.py`
- `pkg/pyepo/model/l2r/cost_diagnostics.py`
- `pkg/pyepo/model/l2r/cvrp_trace.py`
- `tests/test_l2r_upper_trace.py`
- 本报告 `LECTURE14_UPPER_MODEL_REPORT.md`

修改文件：

- `pkg/pyepo/model/l2r/__init__.py`（导出新增公共接口）
- `.vscode/launch.json`（将新测试加入 `L2R: Run All Tests`）

未修改：`L2R/` 原生源码、checkpoint、PyEPO 的 DFL/SPO+ 训练流程、已有 TSP/CVRP 推理算法。

---

## 1. 实际源码版本与环境

### 1.1 代码版本

- PyEPO 工作仓库：`C:\Users\spsye\PyEPO`
- 分支：`feature/pyeop-integration`
- 本报告开始时 HEAD：`51fd5c0 Add Lecture 13 CVRP input adapter and embedding checks`
- 远程：用户自己的 PyEPO fork（`guqingyip-hash/PyEPO`）
- 内置 L2R 源码：`C:\Users\spsye\PyEPO\L2R`
- 对应外部 L2R 仓库分支：`feature/cost-aware-cvrp`，基线提交：`bdb1af0 Merge pull request #2 from CIAM-Group/fix/cvrp-padding-and-env-assertions`
- 实际使用的 L2R 源码与权重均为**本地内置副本**；没有重新训练、没有下载替代权重。

### 1.2 运行环境

| 项目 | 实际值 |
|---|---|
| Python | 3.12.13 |
| PyTorch | 2.15.0+cpu |
| NumPy | 2.5.5 |
| SciPy | 1.18.1 |
| pytest | 9.2.0 |
| Device | CPU |
| Checkpoint | `C:\Users\spsye\PyEPO\L2R\pretrained\cvrp_best.pt` |
| Checkpoint 大小 / SHA-256 | 4,715,347 bytes / `F7E5A9BEC3F08398F32ED9C5923D94281D981DFC35451D5B6AEB6C35EFC0F83E` |

### 1.3 读取的实际源码位置

| 文件 | 关键函数/位置 |
|---|---|
| `L2R/model/CVRPModel.py` | `CVRPUpperModel` 类从第 7 行开始；`pre_forward` 44–63；`set_kv` 65–70；`forward` 72–120 |
| `L2R/model/CVRPModel.py` | `Wq_last` 91；`alpha_attn` 距离偏置 96；调用 AAFM 98；`alpha_com` 偏置 102；`single_head_key` 投影 104；调用 Compatibility 107；`select_next_node` 112；全局分数 scatter 114–115 |
| `L2R/model/Model_Lib.py` | `compatibility` 7–25；`select_next_node` 27；`get_encoding` 63；`adaptation_attention_free_module` 77–157（Upper 使用 77–115 的正常指数加权路径） |
| `L2R/env/CVRPEnv.py` | `step` 212–299（静态缩减 232–237，硬性容量/访问掩码 249–262）；`get_upper_input` 331–369；`update_cur_scores` 371–381；`get_lower_transformed_neighbors` 383–460；`data_transform` 462–476 |
| `L2R/inference.py` | `L2RSolver` 只在初始化时加载真实 Upper/Lower 权重；`solve` 中按原生流程做归一化、rollout；不调用 `Tester` 的 CUDA 统计分支 |
| `L2R/test_config.py` | CVRP 配置使用 `./pretrained/cvrp_best.pt`、`lower_neighbors_num=50` |

注意：报告中的行号对应本地内置副本；源码是实际执行对象，没有根据教学预期改写原生公式或候选策略。

---

## 2. Upper Model 数学公式与函数对应关系

### 2.1 静态编码与缓存（每个实例只算一次）

`pre_forward(reset_state)` 将 depot 与客户节点拼成输入特征：

- depot 特征：`(x_depot, y_depot, 0)`；
- 客户特征：`(x_i, y_i, demand_i / capacity)`；
- 输入特征形状 `(B, N+1, 3)`，其中 `N` 是客户数（本例 N=100，因此总节点数 101）。

对应代码：

```text
H = embedding(depot_node_xy_demand)
K = Wk(H)
V = Wv(H)
single_head_key = H
log_scale = log2(N)
```

`set_kv` 中 `self.single_head_key = encoded_nodes`，因此：

- `K`、`V` 是投影后的 Key / Value；
- `single_head_key` 保存的是**原始节点 Embedding H**，并未经过 `Wk`。

### 2.2 动态 Query

每个解码步骤 `t`：

```text
h_t = H[current_node_t]
q_t = Wq_last([h_t ; load_t])
```

`load_t ∈ [0,1]` 是当前剩余容量比例。`Wq_last` 输入维度 `128 + 1 = 129`，输出 Query 维度 128。当前节点或 Load 改变时 Query 重新计算；静态 H/K/V 不重算。

### 2.3 AAFM 与距离偏置

Upper 只看经过硬约束和 Static Reduction 后的候选集合 `C_t`（大小 `m_t`）。候选距离 `d_t[j]` 来自环境归一化坐标的欧氏距离。

```text
b_attn[t,j] = -log_scale * alpha_attn * d_t[j]
effective_bias[t,j] = b_attn[t,j] + ninf_mask[t,j]
```

注意：`log_scale = log2(problem_size)`，这里 `problem_size` 是**客户数 N**，不是总节点数 N+1。

实际 AAFM（`Model_Lib.py:77–115`）按特征维度计算：

```text
sigmoid_q = sigmoid(q)

numerator[d]   = Σ_j exp(effective_bias[j]) * exp(k[j,d]) * v[j,d]
denominator[d] = Σ_j exp(effective_bias[j]) * exp(k[j,d])
weighted[d]    = numerator[d] / denominator[d]
context[d]     = sigmoid_q[d] * weighted[d]
```

其中 `d = 0..127`。等价地，若对每个特征维 `d` 独立定义权重：

```text
w[j,d] = softmax_j(effective_bias[j] + k[j,d])
out[d] = sigmoid(q[d]) * Σ_j w[j,d] * v[j,d]
```

这里的“按特征维度”是 AAFM 的关键：`softmax` 在候选集合 `j` 上做，**每个特征维 d 分别归一化**，不是所有维度共享一个标量权重。官方实现使用 `exp(bias) @ (exp(k) * v)` 与 `exp(bias) @ exp(k)` 的比值，没有显式减最大值；稳定参考实现使用 float64 并减去每个特征维上的最大值。

### 2.4 Compatibility 与全局分数

`forward` 中：

```text
single_k = get_encoding(self.single_head_key, candidate_indices)
score = AAFM_OUT @ single_k^T / sqrt_embedding_dim
b_com = -log_scale * alpha_com * d_t
logits = logit_clipping * tanh(score + b_com)
masked_logits = logits + ninf_mask
prob = softmax(masked_logits, dim=-1)
```

`sqrt_embedding_dim = sqrt(128) = 11.3137085`，`logit_clipping = 10`。

**关键确认（源码与 Trace 一致）：**

- Compatibility 使用的 `single_k` 来自 `self.single_head_key`；
- 因此 Compatibility 使用的是**原始节点 Embedding H**，不是经过 `Wk` 投影后的 Key `K`；
- `Wk(H)` 只用于 AAFM 的 `key`。

最后：

```text
upper_scores = zeros(B, N+1) 并 scatter 到候选全局节点索引
selected = select_next_node(upper_scores_restricted, eval_type)
```

Upper Model 输出的是候选上的概率/分数并给出一个候选选择；实际最终路线由 Upper 的分数排序缩小候选范围后，再由 Lower Model 在候选中选择，不能把 Upper 的 `argmax` 直接当成最终 visited node。

---

## 3. QKV Shape Trace

### 3.1 真实 CVRP-100 实例

实例：客户数 100（总节点 101），容量 50，seed=7；坐标与需求由固定随机数生成。使用真实 `cvrp_best.pt`。

静态张量：

| 张量 | Shape | 说明 |
|---|---|---|
| `global_features` | `(1, 101, 3)` | depot + 100 个客户特征 |
| `global_embedding H` | `(1, 101, 128)` | 静态节点 Embedding |
| `cached_k` | `(1, 101, 128)` | `Wk(H)` |
| `cached_v` | `(1, 101, 128)` | `Wv(H)` |
| `single_head_key` | `(1, 101, 128)` | 与 H 数值相同，Compatibility 使用 |
| `embedding_call_count` | `1` | 整个实例只调用一次静态 embedding |
| `log_scale` | `6.643856189775` | `log2(100)` |

静态张量内容校验摘要：

```text
H hash: afa47043bd3c63f9
K hash: 86531fa7b178a409
V hash: f8596d14749d1704
```

H、K、V 的内存身份与数值在全部 110 个 Upper 执行步中保持不变；每个步骤中候选 K/V/Embedding 与静态缓存对应行的最大数值差均为 0.0。

### 3.2 单个 Upper 步骤的 Shape（step 0）

此时 `current_node = 0`（depot），`load = 1.0`，`problem_size = 100`。

| 张量/量 | Shape / 值 |
|---|---|
| `query_input` | `(1, 1, 129)` |
| `query` | `(1, 1, 128)` |
| `current_embedding` | `(1, 1, 128)` |
| `candidate_indices` | 90 个候选 |
| `candidate_k` | `(1, 90, 128)` |
| `candidate_v` | `(1, 90, 128)` |
| `candidate_embeddings` | `(1, 90, 128)` |
| `candidate_distances` | `(1, 1, 90)` |
| `candidate_mask` | `(1, 1, 90)` |
| `upper_scores` | `(1, 101)` |
| AAFM 分子/分母/Context | `(1, 1, 128)` |
| Compatibility Logit / 概率 | `(1, 1, 90)` / `(1, 90)` |

### 3.3 QKV 数值样本（step 0，前 6 维）

```text
current_embedding[:6] =
  [ 0.23491071, 0.51156288, -0.75349110, -0.45407614, -0.93142688, 0.73083663 ]

query_input[:6] =
  [ 0.23491071, 0.51156288, -0.75349110, -0.45407614, -0.93142688, 0.73083663 ]
  (前 128 维是 current_embedding，最后 1 维是 Load=1.0)

query[:6] =
  [ -1.55064905, 1.50625527, 0.09297474, 1.24099624, 2.18250346, -0.67358154 ]
query_norm = 15.36816883

candidate 0 (global node 77):
  K[:6] = [-0.45934033, 0.74359387, -0.23000711, 1.21011722, 0.29191178, 1.22751284]
  V[:6] = [-0.08687060, -1.68559420, 1.08049786, 1.71502066, 1.63054359, -1.11166012]
  H[:6] = [ 0.16755010, 0.54509056, -0.77103651, -0.53441358, -0.98610294, 0.83660233]
```

`K` 与 `H` 明显不同，符合“K = Wk(H)”且 Compatibility 使用 H 的源码事实。

### 3.4 Dynamic Query 对 Load 的响应

在专门的动态性测试中：

- 同一节点的静态 H/K/V 保持不变；
- 把当前状态 `load` 从真实值改为 `0.5` 后重新调用官方 Upper forward；
- `query_input[..., -1]` 随之变化，`query` 改变；
- 而 `current_embedding`、`candidate_k`、`candidate_v` 与静态缓存完全一致（数值差 0.0，data_ptr 相同）；
- 真实 rollout 中，step 0 与 step 1 的 Query 最大绝对差为 `0.10793376`，静态缓存不变。

---

## 4. 一次完整的 AAFM 数值计算过程（真实 step 0）

### 4.1 参数与候选距离

```text
log_scale = 6.643856189775
alpha_attn = 0.98906678（checkpoint 实际值，正数）
candidate_distances（前 6 个候选，按 candidate index 顺序）=
  [0.07521257, 0.09268981, 0.10494726, 0.11962119, 0.12131668, 0.12693261]
```

### 4.2 Attention Distance Bias

按公式 `b_attn = -log_scale * alpha_attn * distance`：

```text
adaptation_bias（前 6 个候选）=
  [-0.49423814, -0.60908490, -0.68963128, -0.78605688, -0.79719830, -0.83410180]
ninf_mask（前 6 个候选）= [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
effective_bias = adaptation_bias + ninf_mask
```

说明：官方 Upper 在这一步实际传给 AAFM 的候选集合已经过滤掉不可行/被缩减节点，因此这次真实调用的 `ninf_mask` 全是 0，尽管接口 `has_mask=True`。真实 `-inf` 掩码场景由合成测试单独覆盖。

### 4.3 Query 与 sigmoid(Query)

```text
query[:6] =
  [-1.55064905, 1.50625527, 0.09297474, 1.24099624, 2.18250346, -0.67358154]

sigmoid(query)[:6] =
  [0.17499255, 0.81850553, 0.52322698, 0.77573735, 0.89866728, 0.33769536]
```

### 4.4 分子、分母、加权 Value 与 Context

对所有 90 个候选聚合后，前 6 个特征维的结果：

```text
numerator[:6] =
  [-0.75028431, -25.83548546, 7.56273079, 40.56371307, 18.22869301, -26.60066986]

denominator[:6] =
  [6.49318600, 16.95269394, 7.43527174, 25.02289200, 11.85108948, 26.73919868]

weighted_value[:6] = numerator / denominator =
  [-0.11554949, -1.52397525, 1.01714253, 1.62106419, 1.53814495, -0.99481928]

context[:6] = sigmoid_query * weighted_value =
  [-0.02022030, -1.24738216, 0.53219640, 1.25752008, 1.38228059, -0.33594584]
context_norm = 12.3512249
```

### 4.5 数值核对

- 将官方实际 context 与用相同指数加权公式在 CPU 上独立重算的结果比较：最大绝对误差 `0.0`；
- 与 float64、逐特征维减最大值的稳定 Softmax 参考实现比较：最大绝对误差 `5.690171485106532e-07`；
- `finite = True`，无 NaN/Inf；
- 整个 trace 中每个步骤的最大误差均满足测试阈值（官方重算 ≤ 1e-5，稳定参考 ≤ 1e-4）。

稳定参考实现对应 `aafm_stable_reference`，其中对每个特征维 `d`：

```text
logits[j] = effective_bias[j] + k[j,d]
w[j]      = exp(logits[j] - max_j logits[j]) / Σ_l exp(logits[l] - max_j logits[j])
weighted[d] = Σ_j w[j] * v[j,d]
context[d]  = sigmoid(q[d]) * weighted[d]
```

这一步也说明官方 AAFM 是“每个特征维各自在候选轴上做 Attention 聚合”。本报告没有替换官方实现，只在测试/追踪中计算参考值。

---

## 5. Compatibility 数值计算过程（真实 step 0）

### 5.1 使用的输入

- Context：上面的 AAFM 输出，`(1, 1, 128)`；
- `single_head_key`：原始节点 Embedding H，`(1, 101, 128)`；
- 候选节点索引前 8 个：`[77, 9, 69, 74, 24, 21, 55, 22]`；
- `sqrt_embedding_dim = 11.3137085`；
- `logit_clipping = 10.0`；
- `alpha_com = 1.02316391`（checkpoint 实际值，正数）；
- `log_scale = 6.643856189775`。

### 5.2 前 8 个候选的逐项数值

| 全局节点 | dot product `context · H` | scaled `/sqrt(128)` | compat bias | logits before tanh | logits after tanh | probability |
|---:|---:|---:|---:|---:|---:|---:|
| 77 | -71.35035706 | -6.30654049 | -0.51127654 | -6.81781721 | -9.99997616 | 0.01111132 |
| 9 | -70.83579254 | -6.26105881 | -0.63008255 | -6.89114141 | -9.99997902 | 0.01111129 |
| 69 | -67.07747650 | -5.92886734 | -0.71340567 | -6.64227295 | -9.99996567 | 0.01111144 |
| 74 | -68.83749390 | -6.08443260 | -0.81315541 | -6.89758778 | -9.99997997 | 0.01111128 |
| 24 | -66.30720520 | -5.86078453 | -0.82468092 | -6.68546534 | -9.99996948 | 0.01111140 |
| 21 | -64.98551178 | -5.74396229 | -0.86285663 | -6.60681915 | -9.99996376 | 0.01111146 |
| 55 | -70.93286133 | -6.26963854 | -0.96552932 | -7.23516798 | -9.99998951 | 0.01111118 |
| 22 | -63.52217102 | -5.61461973 | -1.07169902 | -6.68631887 | -9.99996948 | 0.01111140 |

### 5.3 核对结果

- 候选 mask 在本步全为 0，`masked_logits` 与 tanh 后 logits 相同；
- 对 90 个候选做 softmax 后，概率和为 `1.00000012`（float32 表示误差）；
- 恢复至全局 101 维节点索引后的 `upper_scores` 之和为 `1.0`；
- 独立重算 Compatibility 的最大误差为 `0.0`；
- `candidate_embeddings` 与 `single_head_key` 对应行完全一致，而 `candidate_k` 是 `Wk(H)`，二者不相等；
- 本步所有候选的 tanh 后 logit 约为 `-10`，因此概率接近均匀分布 —— 这是**实际 checkpoint 计算出来的数值现象**，并非实现错误；不能用“教学上应该更有区分度”去修改它；
- 本步 Upper Score 排序前 10 为 `[21, 69, 22, 24, 77, 9, 74, 53, 76, 59]`；最终选中的节点是 `55`，因为 Upper 先生成候选顺序供 Lower 在最多 50 个候选内选择，Upper 的 top-1 不等同于最终路线节点。

---

## 6. 候选筛选全过程

### 6.1 代码与数学步骤对应

`CVRPEnv.step` 的真实顺序：

1. 更新当前节点，计算 `cur_dist = cdist(cur_xy, depot_node_xy)`；
2. **Static Reduction**：按距离排序，从客户节点（排除 depot）中取最远的 `int(reduction_percentage * problem_size)` 个，在 `cur_dist` 中置为 `inf`（`CVRPEnv.py:233–237`）；
3. **硬可行性**：根据已访问集合和当前 Load 生成 `ninf_mask`；容量不足的客户被置 `-inf`（249–262）；被访问节点和不可行节点对 Upper 也不可见；
4. `get_upper_input` 统计 `cur_dist < 2` 的节点作为有效候选；若所有候选都被遮掉，触发回退：选择 `cur_dist_clone`（缩减前距离）中的最近有效节点，令有效数为 1（331–369）；
5. Upper 在有效候选上算分数，`update_cur_scores` 把分数写回并做降序排序（371–381）；
6. Lower 使用 `neighbors_num = min(cur_valid_num, lower_neighbors_num)`，在本 CVRP 配置中 `lower_neighbors_num = 50`，取排序后的候选子集，再在局域坐标/需求/load 编码下选择下一节点（383–460）。

区分：

- **硬可行性约束**：访问约束 + 容量约束（不可违反）；
- **Static Reduction**：启发式搜索空间缩减（不是可行性判断，且可能把真实高质量候选排除，见第 8 节）；
- Depot 不被 Static Reduction 排除，因为它不在 `cur_dist[:, 1:]` 中；Depot 作为候选动作由访问约束与容量约束控制。处于 depot 时 depot 自身被访问掩码排除；离开 depot 后 depot 重新可作为回程候选；全部节点完成时 depot 是唯一可见动作。

### 6.2 真实 step 0 的候选筛选

| 阶段 | 数量/节点 |
|---|---|
| 全节点 | 101（0..100） |
| 硬可行（含 depot 内可能） | 100 个客户；depot 不可行 |
| 已访问排除 | `[0]` |
| 容量排除 | 0 个（初始 Load=1） |
| 其他硬性排除 | 无 |
| Static Reduction 排除 | `[10, 11, 16, 18, 33, 49, 79, 92, 93, 98]` |
| 回退触发 | 否 |
| 回退前有效数 | 90 |
| Upper 参与评分节点数 | 90 |
| `lower_neighbors_num` 参数 | 50 |
| 进入 Lower 的节点数 | 50，前 10 个为 `[21, 69, 24, 22, 77, 9, 74, 53, 76, 59]` |
| Lower 最终选中 | 55 |
| depot 是否在 hard / upper / lower 候选 | 否 / 否 / 否 |

注意：`upper_candidate_ranking_top10` 是按 Upper 分数降序得到的 `[21, 69, 22, 24, 77, 9, 74, 53, 76, 59]`；`selected_node=55` 在 Lower 的 50 个候选集合内，但不在 Upper 分数 top 10 中。这符合“Upper 排序、Lower 选择”的原生链路。

### 6.3 容量约束与回退的真实测试

- **容量排除测试**：6 个需求为 9 的客户、容量 10。第一次从 depot 选客户后，下一状态 depot 为唯一硬可行节点，其他 5 个客户均被容量排除；每辆客户均为单客户路线（`[[0,1,0],...]`），共 12 个解码步骤。说明容量约束是硬性 mask，不是 Static Reduction。
- **Static Reduction 回退测试**：令 `reduction_percentage = 1.0`，2 个客户的小实例上，回退前有效候选数为 0；回退触发后 Upper/Lower 仅保留 `cur_dist_clone` 中最近的节点（本例 node 2），仍能完成路线；随后恢复原参数 `0.1`。
- 110 步完整 rollout 中的聚合统计：

| 指标 | 值 |
|---|---:|
| Upper 执行步数 | 110 |
| hard feasible 数 min–max | 1 – 100 |
| static reduction 数 min–max | 0 – 10 |
| Upper 候选数 min–max | 1 – 90 |
| Lower 候选数 min–max | 1 – 50 |
| 回退触发步数 | 0 |
| Lower 候选中包含 depot 的步数 | 90 |

（回退为 0 是这组具体实例的观测结果；回退路径由专门测试覆盖。）

---

## 7. 实际 checkpoint 参数

从真实 `L2R/pretrained/cvrp_best.pt` 加载后的参数：

| 参数 | 实际值 |
|---|---:|
| `alpha_attn` | `0.98906678`（正） |
| `alpha_com` | `1.02316391`（正） |
| Upper 参数量 | 49,794 |
| Lower 参数量 | 1,121,671 |
| `embedding_dim` | 128 |
| `sqrt_embedding_dim` | 11.3137085 |
| `logit_clipping` | 10.0 |
| `decoder_layer_num` | 6 |
| `ff_hidden_dim` | 512 |
| 实际 `lower_neighbors_num` | 50 |
| `reduction_percentage` | 0.1 |
| `log_scale`（N=100） | 6.643856189775 |

`alpha_attn` 和 `alpha_com` 的符号不是由公式假定的：本 checkpoint 两者均为正数。代码与测试均未假设“必然为正”，只是记录实际值；其他 checkpoint 需要重新读取。

---

## 8. 真实成本与代理距离的诊断结果

### 8.1 诊断构造

为了同时覆盖负成本、非欧氏成本以及“真实成本高但代理距离筛掉”的情况，构造：

```text
D = 坐标的全局欧氏距离矩阵
C_true = D - 1.0 + 对称高斯噪声(seed=123, sigma=0.15) + 将 depot 到 node 93 的边设为 -100
```

- 负元素个数：9,797；
- 最小成本：-100.0；
- 违反三角不等式的三元组数：864,853；
- `node 93` 是 depot 的代理距离最远节点；把它的真实成本设为 -100，是为了压力测试“代理距离筛掉优质真实成本候选”的诊断能力；
- `C_true` 与 `D` 均**原样保留**，没有裁剪负成本、没有做成本平移、没有假设 CVRP 上统一平移保持最优解；
- 诊断只被记录，不参与 official Upper/Lower 计算；推理路径仍使用原生坐标代理距离，且 `C_true` 与 `D` 在 trace 前后的数组相等。

### 8.2 step 0 诊断结果

当前节点 0，诊断池为 100 个硬可行客户，保留集合为进入 Lower 的 50 个候选。

```text
true top-5  = [93, 13, 76, 53, 77]
proxy top-5 = [77, 9, 69, 74, 24]
overlap     = [77], ratio = 0.2
Kendall tau = 0.72242424
Spearman rho = 0.87294329
screened_out_true_top_k = [93]
any_true_top_k_screened_out = true
```

真实成本排序前 10（在池内，越小越优）：

```text
[93, 13, 76, 53, 77, 88, 69, 55, 24, 9]
```

代理距离排序前 10：

```text
[77, 9, 69, 74, 24, 21, 55, 22, 13, 88]
```

其中 node 93 在静态缩减中位于被排除的 10 个节点中，因此被 Upper/Lower 候选链排除。这直接展示了“代理距离筛选可能漏掉真实低成本候选”，为未来真实成本注入提供了可观测依据；但本讲没有把 `C_true` 注入官方网络。

### 8.3 110 步聚合结果

| 指标 | 值 |
|---|---:|
| 含 `any_true_top_k_screened_out=True` 的步骤数 | 6 / 110 |
| 平均 top-5 overlap ratio | 0.68909091 |
| 平均 Kendall tau | 0.66438853 |
| 平均 Spearman rho | 0.82144725 |

注意：这些统计基于人工压力测试的 `C_true`，只用于验证诊断接口能测出该现象，不代表真实业务数据集的性能结论，也不构成“真实成本注入已完成”。

---

## 9. 测试执行命令及真实结果

### 9.1 Lecture 14 新测试

命令（在 `C:\Users\spsye\PyEPO` 下）：

```powershell
& .\.venv\Scripts\python.exe -m pytest tests\test_l2r_upper_trace.py -v
```

真实结果：

```text
platform win32 -- Python 3.12.13, pytest-9.2.0, pluggy-1.7.0
collected 12 items

test_trace_is_off_by_default_and_matches_plain_solve PASSED
test_qkv_shapes_and_static_cache_real_checkpoint PASSED
test_dynamic_query_changes_with_load_but_static_cache_does_not PASSED
test_aafm_formula_reference_and_bias_real_trace PASSED
test_aafm_official_vs_stable_reference_synthetic PASSED
test_compatibility_formula_raw_embedding_and_global_scores PASSED
test_compatibility_reference_mask_synthetic PASSED
test_candidate_space_tracking_real_cvrp100 PASSED
test_hard_capacity_exclusion_from_real_env PASSED
test_static_reduction_fallback_real_env PASSED
test_cost_proxy_alignment_synthetic_and_negative_non_euclidean PASSED
test_real_cost_diagnostics_integration PASSED

12 passed in 7.98s
```

覆盖对应关系：

| 要求 | 对应测试 |
|---|---|
| QKV shape 一致性 | `test_qkv_shapes_and_static_cache_real_checkpoint` |
| 静态 KV 缓存一致性 | 同上 + `test_dynamic_query...` |
| Dynamic Query 对 Load 的响应 | `test_dynamic_query_changes_with_load_but_static_cache_does_not` |
| AAFM 参考公式一致性 | `test_aafm_formula_reference_and_bias_real_trace`、`test_aafm_official_vs_stable_reference_synthetic` |
| 不可行候选 mask | `test_aafm_official_vs_stable_reference_synthetic`、`test_compatibility_reference_mask_synthetic`、`test_hard_capacity_exclusion_from_real_env` |
| AAFM 数值稳定性 | 两个 AAFM 测试（含带 `-inf` mask 的合成输入） |
| Compatibility 一致性 | `test_compatibility_formula_raw_embedding_and_global_scores`、`test_compatibility_reference_mask_synthetic` |
| 候选概率归一化 | `test_compatibility_formula_raw_embedding_and_global_scores` |
| 全局/局部索引映射 | `test_candidate_space_tracking_real_cvrp100`、`test_compatibility...` |
| Static Reduction 回退 | `test_static_reduction_fallback_real_env` |
| Trace 开关一致性 | `test_trace_is_off_by_default_and_matches_plain_solve` |
| 原有 TSP/CVRP 回归 | 下方完整测试套件 |

### 9.2 完整本地回归

命令：

```powershell
& .\.venv\Scripts\python.exe -m pytest tests -q
```

真实结果：

```text
159 passed in 10.64s
```

即：Lecture 14 新增 12 项 + Lecture 13 的 36 项 + 之前 111 项，共 159 项全部通过。真实 checkpoint 在测试中被实际加载并执行，不是用随机权重替代。

### 9.3 真实推理与追踪的一致性

同一 CVRP-100 实例一次实际运行：

| 项目 | 值 |
|---|---:|
| 普通推理时间 | 0.831 s |
| 开启全步骤追踪时间 | 1.099 s |
| 路线数 | 10 |
| 普通/追踪路线一致 | 是 |
| 选中序列长度 | 111（101 节点 + 10 条路线回库） |
| 归一化欧氏距离 | 16.1366920471（两者一致） |

追踪时间高于是因为复制了大量中间张量并计算参考公式；它只用于调试，默认关闭时没有这些开销。

---

## 10. 为 Lecture 15 保留的接口

### 10.1 高层调用

```python
from pyepo.model.l2r import CVRPTracer, diagnose_cost_proxy_alignment

tracer = CVRPTracer(
    solver,                    # L2RSolver，已加载真实 checkpoint
    enabled=True,              # 默认 False
    record_steps=None,         # None=记录全部 Upper 步；可给 [0, 2]
    top_k=5,                   # 真实成本/代理距离诊断的 K
)
result = tracer.solve(
    coords, demands, capacity,
    original_cost_matrix=C,    # 仅诊断；负数/非欧氏原样保留
)
trace = result.trace
step0 = trace.steps[0]
```

默认 `CVRPTracer(solver)` 的 `enabled=False`，完全走原生求解路径；测试确认其路线、序列和归一化距离与直接调用 `solver.solve` 一致。追踪器在 `with` 结束时自动恢复被临时包装的 `pre_forward` 和模块级函数，不永久改动官方模型。

### 10.2 可观测对象

- `UpperTraceSession(upper_model, enabled=True, record_steps=None)`
  - `session.steps`：每一步的 `UpperStepTrace`；
  - `step.model`：QKV、AAFM、Compatibility 张量及形状；
  - `step.model.static_cache_unchanged` / `static_cache_identity`：静态缓存一致性检查结果。
- `CVRPTrace`
  - `static`：静态特征、H/K/V、`single_head_key`、`log_scale` 和参数值；
  - `steps`：`TracedCVRPStep` 列表；
  - `original_cost_matrix`、`proxy_distances`：诊断副本；
  - `num_customers`、`coordinate_scale`、`coordinate_offset` 等元数据。
- `TracedCVRPStep`
  - `model`：`UpperStepTrace`（QKV/AAFM/Compatibility）；
  - `candidates`：`CandidateSpaceRecord`（全部节点、硬可行、已访问、容量排除、Static Reduction、回退、Upper 排序、Lower 候选、Depot 状态等）；
  - `cost_diagnostics`：当前步骤的 `CostProxyAlignment`。
- 诊断接口：
  - `proxy_distance_matrix(coords)`；
  - `diagnose_cost_proxy_alignment(cost_matrix, proxy_distances, *, current_node, pool_nodes, kept_nodes=None, top_k=5)`；
  - 可直接对任意真实成本矩阵调用，不需要构造追踪器。
- 数学参考接口（测试/研究用，不替换正式模型）：
  - `aafm_stable_reference(q, k, v, adaptation_bias, ninf_mask=None)`；
  - `aafm_official_statistics(q, k, v, adaptation_bias, ninf_mask=None)`；
  - `compatibility_reference(q_out, nodes_embedded, cur_bias, ninf_mask, *, sqrt_embedding_dim, logit_clipping)`。

### 10.3 Lecture 15 的接入点与边界

1. 若未来要做真实成本注入，候选筛选记录与 `CostProxyAlignment` 已经能离线比较 Original Cost vs Proxy Distance，并可评估真实 top-K 被 Static Reduction/邻域截断筛掉的比例；
2. 注入前不应假定 CVRP 的普通全局成本平移保持最优解（本报告未做该假设，也未做平移）；
3. 正式 Upper/Lower 网络、距离偏置和候选策略目前均未被修改；`alpha_attn`、`alpha_com` 的实际符号/数值已记录；
4. 追踪开销只存在于 `enabled=True` 时；默认推理路径与之前的 159 项回归保持兼容。

---

## 附：未完成/刻意未做事项

- 未修改 `CVRPUpperModel`、`Model_Lib`、`CVRPEnv` 的原生计算；
- 未把真实成本或 `C_true` 注入官方 AAFM/Compatibility 距离偏置；
- 未重新训练网络，未改动 checkpoint；
- 未引入 Static Reduction、Distance Bias、Lower Model 或候选策略的新算法；
- 本报告中的成本—代理诊断结论来自一个刻意构造的负/非欧氏压力测试实例，不应当作为真实业务性能或最优性结论。
