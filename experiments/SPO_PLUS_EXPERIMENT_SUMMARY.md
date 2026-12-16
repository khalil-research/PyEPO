# SPO+ 小规模 CVRP 对照实验总结

## 1. 实验范围

本实验只验证 **PyEPO × L2R CVRP 的基础 SPO+ 训练闭环**，不是性能基准测试。流程为：

```text
特征 x → Linear Predictor 预测成本 → 节点势函数转换 / MDS + Stress
→ 原生 L2R-CVRP 推理 → PyEPO 合法路线与决策向量 → 原始成本目标值
```

训练期间没有修改 L2R 网络、候选筛选、Distance Bias、Attention 或预训练权重。

## 2. 配置

配置文件：`experiments/spo_plus_config.json`

| 项目 | 值 |
|---|---|
| 实例 | CVRP8（1 个 Depot + 7 个客户） |
| 特征维度 | 5 |
| 节点坐标 | 8 个固定基准点的 5 维空间变形，特征与真实几何/成本存在明确关系 |
| 真实成本 | 二维欧氏距离（28 条无向边） |
| 数据划分 | Train / Val / Test = 64 / 16 / 20 |
| 需求 | 每个客户固定为 2 |
| 容量 | 8.0 |
| 车辆上限 | 4 |
| Predictor | Linear(5 → 28) |
| 优化器 | Adam，学习率 0.001，Batch Size 4，Epochs 10 |
| Seed | 42 |
| Processes / Solve ratio | 1 / 1.0 |
| 精确标签 | 小规模精确 CVRP 动态规划（Held-Karp + 子集划分 DP） |
| Geometry | EDM tolerance 1e-8，Stress 最大迭代 200，ftol 1e-7 |

三个实验组除损失函数/训练求解器外，使用同一份数据、同一初始 Predictor 参数、同一训练超参数：

- **A**：MSE + Linear Predictor。
- **B**：SPO+ + Exact Solver。
- **C**：SPO+ + Geometry-Adapted L2R Solver。

## 3. 运行命令

```powershell
cd C:\Users\spsye\PyEPO
& .\.venv\Scripts\python.exe experiments\spo_plus_experiment.py
```

单 Batch 预检：

```powershell
& .\.venv\Scripts\python.exe experiments\spo_plus_experiment.py --preflight-only
```

## 4. 预检结果

同一个 Batch `[13, 5, 11, 29]` 完成 Forward → Loss → Backward → Optimizer Step：

| 实验组 | Loss | 有限性 | Predictor 参数变化 | 最大参数变化 | L2R 权重不变 | L2R 可训练参数 |
|---|---:|---|---|---:|---|---:|
| A MSE / Linear | 0.476753 | 是 | 是 | 0.001000 | 不适用 | — |
| B SPO+ / Exact | 6.893323 | 是 | 是 | 0.001000 | 不适用 | — |
| C SPO+ / L2R | 5.167224 | 是 | 是 | 0.001000 | 是（最大变化 0.0） | 0 |

预检中 C 组 4 次 L2R 求解全部成功，原始可行率 100%，修复后可行率 100%。

## 5. 三个实验组结果

Test 指标全部在 20 个测试实例上计算。Regret 定义为：

```text
100% × (预测成本所选解的原始成本 − 测试实例精确最优成本) / 精确最优成本
```

| 指标 | A：MSE + Linear | B：SPO+ + Exact | C：SPO+ + L2R |
|---|---:|---:|---:|
| 最后 Epoch 训练 Loss | 0.315058 | 3.756829 | 2.456715 |
| Train Loss（Epoch 1 → 10） | 0.484153 → 0.315058 | 6.896994 → 3.756829 | 5.414205 → 2.456715 |
| Test MSE | **0.339140** | 0.473290 | 0.488021 |
| Test Regret（Exact 评价） | 31.4518% | **19.8066%** | 22.1200% |
| Test Regret（L2R 评价） | 27.8268% | **24.2808%** | 26.7850% |
| 训练总时间 | 0.0836 s | 3.0648 s | 36.4871 s |
| 平均训练求解时间 | 不适用 | 4.4301 ms | 56.5775 ms |
| Test Exact 平均求解时间 | 4.2556 ms | 4.5445 ms | 4.1201 ms |
| Test L2R 平均求解时间 | 57.1617 ms | 57.1348 ms | 56.0961 ms |
| 训练 L2R/Solver 求解次数 | 不适用 | 640 | 640 |
| 训练求解失败数 | 不适用 | 0 | 0 |
| 训练 L2R 原始可行率 | 不适用 | 不适用 | 99.2188% |
| 训练 L2R 修复后可行率 | 不适用 | 不适用 | 100% |
| Test L2R 原始可行率 | 100% | 100% | 100% |
| Test L2R 修复后可行率 | 100% | 100% | 100% |
| Test L2R Stress 均值 | 1.5749 | 2.2880 | 3.1910 |
| Test L2R Stress 最大值 | 4.2316 | 5.0269 | 8.3105 |
| Predictor 参数是否变化 | 是 | 是 | 是 |
| L2R 权重是否保持不变 | 不适用 | 不适用 | 是（最大变化 0.0） |

补充：A 组在测试集上用 L2R 评价时 Regret 为 27.8268%，低于用 Exact 评价的 31.4518%；这是因为预测成本、Exact 与 L2R 在不同成本向量上得到不同近似/最优解，并不是评测错误。

## 6. 同一扰动成本下的 Oracle Gap

对每个实验组的前 5 个测试实例，使用同一个扰动成本向量：

```text
c_perturbed = 2 × predicted_cost − true_cost
```

分别用 Exact 和 L2R 求解，计算 `c_perturbed` 上的相对差距：

```text
Oracle Gap = 100% × (z_L2R − z_Exact) / |z_Exact|
```

| 实验组 | Oracle Gap 均值 | Oracle Gap 最大值 | 样本数 |
|---|---:|---:|---:|
| A | 23.1625% | 47.0942% | 5 |
| B | 17.3254% | 27.2970% | 5 |
| C | **13.7141%** | 31.3395% | 5 |

C 组 5 个扰动样本的 Oracle Gap 分别为 31.3395%、5.6811%、13.0605%、5.8263%、12.6633%，全部成功求解，原始可行率与修复后可行率均为 100%。

## 7. 原始真实成本的 L2R 基线

在不训练、直接使用测试实例原始真实成本时：

| 指标 | 结果 |
|---|---:|
| Exact 平均求解时间 | 4.0191 ms |
| L2R 平均求解时间 | 46.1779 ms |
| Exact Test Regret | 0.0% |
| L2R Test Regret | 2.6979% |
| L2R 原始可行率 | 100% |
| L2R 修复后可行率 | 100% |
| L2R 平均 Stress | 约 1.31e-30 |

这说明在本题规模下，真实成本反演基本精确（Stress 为数值零），L2R 在真实成本上的近似差距约 2.70%。

## 8. 结果解释与限制

1. **训练闭环已跑通**：A、B、C 三组均完成 10 个 Epoch，状态均为 `ok`；Predictor 参数发生变化，C 组 L2R 权重完全不变且可训练参数为 0。
2. **MSE 组 Test MSE 最好**（0.3391），但精确评价的 Test Regret 最差（31.45%）。
3. **SPO+ + Exact 组在最终 Test Regret 上最好**（Exact 评价 19.81%，L2R 评价 24.28%）。
4. **SPO+ + L2R 组**相对 MSE 组改善了测试 Regret（Exact 评价 31.45% → 22.12%），但弱于 Exact SPO+，且训练成本明显更高（约 36.49 s 对 3.06 s）。
5. C 组训练中有 5 / 640 次原始 L2R 路线不满足 PyEPO 可行域，由已有启发式修复合并；修复后训练可行率 100%，没有求解失败。
6. 这是单随机种子、小规模、线性 Predictor 的闭环实验，不能据此断言方法优劣；下一步可扩大实例规模、数据量和随机种子数，并报告方差。
7. 配置调试说明：最初容量设为 12.0 时，现有启发式修复在 C 组某个训练 Batch 无法处理 7 个等需求客户的单客户路线，C 组训练中止；将固定容量改为 8.0 后重跑完整实验，三组均成功。该修复算法的边界仍是当前实现的已知限制（`experiments/results/spo_plus_failures.csv` 在最终运行中为空）。

## 9. 训练效果图

运行：

```powershell
& .\.venv\Scripts\python.exe experiments\plot_spo_plus.py
```

图：`experiments/figures/fig_spo_plus_training.png`

- 左上：三组每个 Epoch 的平均训练 Loss（对数纵轴）；
- 右上：验证集 MSE；
- 左下：测试集 MSE；
- 右下：训练结束后的 Test Regret（Exact / L2R 评价）与 Oracle Gap 对比。

![SPO+ training curves](figures/fig_spo_plus_training.png)

## 10. 交付文件

- `experiments/spo_plus_experiment.py`：可重复实验脚本
- `experiments/spo_plus_config.json`：独立配置
- `experiments/plot_spo_plus.py`：训练效果图脚本
- `experiments/figures/fig_spo_plus_training.png`
- `experiments/results/spo_plus_preflight.csv`
- `experiments/results/spo_plus_results.csv`
- `experiments/results/spo_plus_epoch_losses.csv`
- `experiments/results/spo_plus_oracle_gap.csv`
- `experiments/results/spo_plus_failures.csv`
- `experiments/results/spo_plus_l2r_true_baseline.csv`
- 本总结：`experiments/SPO_PLUS_EXPERIMENT_SUMMARY.md`
