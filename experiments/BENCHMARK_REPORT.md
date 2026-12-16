# L2R 接入 PyEPO 小规模基准测试

本文件记录一次小规模正确性/效果基准，**不是**论文级的性能实验，也不构成方法优越性结论。

## 运行方式

```powershell
cd C:\Users\spsye\PyEPO
& .\.venv\Scripts\python.exe experiments\benchmark_l2r.py
```

依赖与设置：

- Python 3.12.13（`C:\Users\spsye\PyEPO\.venv`），CPU 推理；
- L2R 真实预训练权重：TSP 使用 `pretrained/tsp_best.pt`，CVRP 使用 `pretrained/cvrp_best.pt`；
- TSP：节点坐标 `uniform(0,1)^2`，成本为欧氏距离，20 个 seed（0..19），规模 `n=10` 与 `n=20`；
- TSP 参考解：`n=10` 用 Held-Karp 精确 DP；`n=20` 用 DFJ 子回路消除的 MILP 精确求解（SciPy/HiGHS），并校验 MILP 目标值与回路成本一致；
- TSP 基线：最近邻（NN）后再做 2-opt（确定性局部搜索）；
- CVRP：20 个节点（1 个仓库 + 19 个客户），容量 50，车辆上限 10，需求 `integers(1, 10)`，10 个 seed（0..9）；成本为欧氏距离；
- CVRP 求解使用当前完整管线 `solve_cvrp_from_model`（客户节点势函数平移、MDS/Stress、L2R 原生推理、基础容量可行插入修复）；
- CVRP 基线：容量约束下的最近邻构造 + 每条路线内部 2-opt；该基线**不是**精确求解器；
- 所有 L2R 目标值均按原始成本向量 `q` 计算（`q @ x`），不是代理坐标距离。

## TSP 结果

汇总（目标值为原始欧氏成本）：

| 规模 | seed 数 | L2R 平均 gap | L2R gap 标准差 | L2R 中位 gap | L2R 最大 gap | L2R 命中精确最优 | 2-opt 平均 gap | L2R 平均耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| n=10 | 20 | +1.00% | 1.83% | 0.00% | 6.25% | 13/20 | +0.38% | 0.044 s |
| n=20 | 20 | +1.14% | 2.15% | +0.24% | 9.11% | 8/20 | +3.34% | 0.095 s |

其中 `gap = (L2R目标值 - 精确最优值) / 精确最优值 × 100%`，越小越好。

观察：

- 全部 40 个 TSP 实例的 MDS 类型都是 `exact_rank_le_2`，Stress 精修全部被跳过（欧氏距离矩阵本身可被二维精确表示）；
- 单实例 demo（seed=7, n=10）的 `+6.25%` 恰好是这 20 个实例里较大的值，不能代表均值；该组平均 gap 约 `+1.00%`；
- `n=10` 时简单 2-opt 的平均 gap 略低于 L2R；`n=20` 时 L2R 的平均 gap 低于该 2-opt 基线。这里没有调参，也没有对不同基线做统计显著性检验。
- 精确解耗时（含 MILP）不参与 L2R 推理耗时；L2R 初始模型加载不计入上表 `solve` 平均耗时。

## CVRP 结果

20 个节点（仓库 + 19 个客户），容量 50，车辆上限 10，10 个 seed。`diff = (L2R目标 - 基线目标) / 基线目标 × 100%`，负数表示 L2R 成本更低。

| seed | L2R 目标值 | NN+2-opt 基线目标值 | diff vs 基线 | L2R 路线数 | 备注 |
|---:|---:|---:|---:|---:|---|
| 0 | 4.819030 | 5.634126 | -14.47% | 2 | |
| 1 | 5.460145 | 6.009557 | -9.14% | 3 | |
| 2 | 4.541529 | 5.652158 | -19.65% | 3 | |
| 3 | 5.471159 | 5.652174 | -3.20% | 3 | |
| 4 | — | 5.105313 | — | — | L2R 原始路线未通过 PyEPO 可行域检查，基础插入修复也未能修复 |
| 5 | 4.995375 | 6.012985 | -16.92% | 2 | |
| 6 | 4.620468 | 6.479916 | -28.70% | 3 | |
| 7 | 5.617543 | 6.346652 | -11.49% | 3 | |
| 8 | 4.429258 | 5.060292 | -12.47% | 2 | |
| 9 | 4.902614 | 6.042827 | -18.87% | 2 | |

汇总：

- 可行求解：**9/10**；
- 9 个成功实例上，L2R 相对该简单基线的平均差值为 **-14.99%**（中位数 -14.47%，范围 -3.20% 到 -28.70%）；
- L2R 平均求解时间约 **0.153 s**；
- 失败实例 seed=4 的报错为 `L2RRouteRepairError: Heuristic CVRP route repair failed: capacity-feasible insertion could not place every customer within the 10-vehicle limit.` L2R 原始路线未通过当前 PyEPO 可行域检查，基础插入修复也未能构造出满足约束的路线；这是启发式修复失败，不能据此判定该实例无可行解。

## 解释与限制

1. 这是一组**小规模随机欧氏实例**的冒烟式基准，非训练集/测试集划分，也不是大规模实验。
2. TSP 使用欧氏成本时二维 MDS 已精确恢复坐标，Stress 全部跳过；因此本组实验**没有测试 Stress 精修的作用**。要测 Stress 需要非欧氏成本或高维/退化实例。
3. CVRP 基线是低保真的 NN+2-opt，不是最优解；L2R 优于该基线不能推出其接近全局最优。seed=4 的失败提示：在 19 客户规模下，当前基础容量插入修复仍可能失败，需要明确记录为启发式失败，而不是实例不可行。
4. 所有结果均来自 CPU 单次运行；没有 GPU、没有 Gurobi、没有修改或重新训练 L2R 权重。

## 实验图

![TSP benchmark](figures/fig_tsp_benchmark.png)

**TSP 图说明**：左图是 L2R 与 NN+2-opt 的平均最优性 gap，误差线为 1 倍标准差；右图是 L2R 每个 seed 的 gap，虚线为均值，红圈标出单实例 demo 的 seed=7（+6.25%），说明它位于分布尾部而非平均水平。

![CVRP benchmark](figures/fig_cvrp_benchmark.png)

**CVRP 图说明**：左图逐 seed 对比 L2R 与 NN+2-opt 基线的原始目标值（越低越好）；右图是 L2R 相对基线的百分比变化，负值表示 L2R 成本更低。seed=4 未画出 L2R 柱子，因为原始路线未通过可行性检查，基础插入修复也失败。

## 产物

- 基准脚本：`experiments/benchmark_l2r.py`
- 画图脚本：`experiments/plot_benchmark.py`
- TSP 逐实例结果：`experiments/results/tsp_benchmark.csv`
- CVRP 逐实例结果：`experiments/results/cvrp_benchmark.csv`
- 图：`experiments/figures/fig_tsp_benchmark.png`、`experiments/figures/fig_cvrp_benchmark.png`
