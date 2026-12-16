# 明日汇报用实验结果（L2R × PyEPO）

本文汇总 2026-12-16 重新运行的三组实验，所有数字均来自本机 CPU 实际运行结果。
这组结果用于展示“接入 + 训练闭环 + 首轮小规模对照”，不是大规模性能结论。

## 1. TSP：L2R vs 精确最优 vs NN+2-opt

设置：`uniform(0,1)^2` 随机二维坐标；`n=10` 用 Held-Karp 精确 DP，`n=20` 用 DFJ MILP/HiGHS 精确求解；
每组 20 个 seed（0..19）；L2R 使用内置 `tsp_best.pt` 真实推理。

| 规模 | L2R 平均 gap | 标准差 | 中位 gap | 最大 gap | 命中精确最优 | NN+2-opt 平均 gap | L2R 平均耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| TSP-10 | +0.996% | 1.829% | 0.00% | 6.25% | 13/20 | +0.376% | 0.043 s |
| TSP-20 | +1.140% | 2.149% | +0.24% | 9.11% | 8/20 | +3.342% | 0.094 s |

要点：

- TSP-20 上 L2R 平均 gap 约 1.14%，低于简单 2-opt 基线的 3.34%；
- TSP-10 上 2-opt 平均 gap 略低（0.38% vs 1.00%），所以不能表述为“全面优于 2-opt”；
- 之前展示的单实例 demo（seed=7, n=10, +6.25%）是该组中较差的样本，不能代表平均水平；
- 所有 TSP 欧氏实例的 MDS 类型均为 `exact_rank_le_2`，Stress 精修被跳过，因此这组实验没有检验 Stress 的作用。

图：`experiments/figures/fig_tsp_benchmark.png`

## 2. CVRP：L2R 完整管线 vs NN+2-opt 基线

设置：20 个节点（1 仓库 + 19 客户），容量 50，车辆上限 10，需求 `integers(1,10)`，坐标 `uniform(0,1)^2`，
10 个 seed（0..9）；L2R 使用 `cvrp_best.pt`，通过 `solve_cvrp_from_model` 走当前完整管线
（客户节点势函数平移 → MDS + Stress → 原生 L2R-CVRP → PyEPO 可行域检查/基础插入修复）。

- 成功求解：**10/10**；
- 所有实例上 L2R 相对 NN+2-opt 基线平均改进：**-14.56%**（中位数 -13.47%，范围 -3.20% 到 -28.70%）；
- L2R 平均求解时间：**0.157 s**；
- seed=4 已由更新后的修复策略修复：从原始路线 2 移出客户 5（需求 5），与单客户路线中的客户 16 组成新路线 `[0, 16, 5, 0]`，保留路线 1、2 的其余客户；最终目标值 4.557366，相对 NN+2-opt 基线 -10.73%，路线数 3/10。
- 修复算法新增“辅助配对”回退：当单客户无法直接插入且池中无第二客户可配对时，从至少保留 3 个客户的现有路线中移出一个客户，与单客户组成新的两客户路线；失败的实例仍会抛出 `L2RRouteRepairError`，不会返回非法解。

注意：这里基线是容量约束最近邻 + 路线内 2-opt，不是精确最优解，因此不能据此推断 L2R 接近全局最优。

图：`experiments/figures/fig_cvrp_benchmark.png`

## 3. SPO+ 小规模训练闭环

设置：CVRP8（7 客户）、5 维特征、64/16/20 训练/验证/测试、需求均为 2、容量 8、车辆上限 4、
Linear Predictor、Adam lr=0.001、batch=4、epochs=10、seed=42、processes=1。
真实标签由精确 CVRP 求解器生成；L2R 权重冻结。

| 实验组 | Test MSE | Test Regret（Exact 评价） | Test Regret（L2R 评价） | Oracle Gap 均值 | 训练总时间 |
|---|---:|---:|---:|---:|---:|
| A: MSE + Linear | 0.3391 | 31.45% | 27.83% | 23.16% | 0.084 s |
| B: SPO+ + Exact | 0.4733 | 19.81% | 24.28% | 17.33% | 3.065 s |
| C: SPO+ + L2R | 0.4880 | 22.12% | 26.78% | 13.71% | 36.487 s |

训练过程与验证：

- 单 Batch preflight 三组均通过；三组 Predictor 参数均发生更新；
- C 组训练期间 L2R 可训练参数为 **0**，权重最大绝对变化为 **0.0**；
- C 组训练阶段 640 次 L2R 求解，0 次失败；原始可行率 **99.22%**，修复后 **100%**；
- 测试集原始/修复后可行率均为 100%；
- 回归测试：`183 passed in 11.43s`。

训练图见 `experiments/figures/fig_spo_plus_training.png`：左上为三组训练 Loss，右上为验证 MSE，左下为测试 MSE，右下为最终 Test Regret（Exact/L2R 评价）与 Oracle Gap 对比。A 组 MSE 曲线最低，但最终 Regret 不如 SPO+ 的 B/C 组；这与上面的表格结论一致。

## 4. 汇报时的表述边界

1. 三组实验规模都小，目的是确认闭环和给出首轮对照信号，不是方法优越性证明。
2. SPO+ + L2R 的 Test Regret（Exact 评价）优于 MSE 组（22.12% vs 31.45%），但仍弱于 Exact SPO+（19.81%），
   且训练耗时高一个数量级（约 36.5 s vs 3.06 s）。
3. CVRP-20 的 10/10 实例在更新修复策略后均成功求解；修复算法仍是启发式，本组成功不保证其他实例一定可修复，失败时会显式报错。
4. 后续更可靠的研究结论需要多种子重复、更大实例规模、更强基线（精确或更强启发式）以及真正的 L2R 真实成本注入实验；
   本阶段没有修改 Attention、Distance Bias、候选筛选或预训练权重。

## 5. 复现命令

```powershell
cd C:\Users\spsye\PyEPO
& .\.venv\Scripts\python.exe experiments\benchmark_l2r.py --skip-cvrp   # TSP
& .\.venv\Scripts\python.exe experiments\benchmark_l2r.py --skip-tsp   # CVRP
& .\.venv\Scripts\python.exe experiments\plot_benchmark.py             # 重新画图
& .\.venv\Scripts\python.exe experiments\spo_plus_experiment.py        # SPO+ 三组
& .\.venv\Scripts\python.exe -m pytest tests -q                       # 回归测试
```

原始结果 CSV：`experiments/results/tsp_benchmark.csv`、`cvrp_benchmark.csv`、`spo_plus_*.csv`。
