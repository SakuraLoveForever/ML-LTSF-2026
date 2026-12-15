# 实验结果索引

## 课程报告的六张核心图

| 图 | 文件 | 实验来源 |
|---|---|---|
| 1 三种子消融增益 | [01_ablation.png](figures/01_ablation.png) | 实验总表 `multi_seed` |
| 2 精度–速度对比 | [02_accuracy_speed.png](figures/02_accuracy_speed.png) | 实验总表 `main`、`efficiency` |
| 3 回看窗口敏感性 | [03_lookback.png](figures/03_lookback.png) | 实验总表 `sensitivity` |
| 4 相对两种基线的主对比误差 | [04_main_comparison.png](figures/04_main_comparison.png) | 实验总表 `main` |
| 5 ETTh2 原始观测变化 | [05_observed_change.png](figures/05_observed_change.png) | ETTh2 原始 CSV 与目标样本顺序 |
| 6 时频混合损失配对 | [06_frequency_loss.png](figures/06_frequency_loss.png) | 实验总表 `freq_loss` |

测试覆盖区间、观测选取规则与文件哈希见 [observation_case.json](figures/observation_case.json)。实验解读见[课程报告](../04_Report/course_report.md)。复画命令见[仓库首页](../README.md#重绘报告图表)。

## 5 号统一实验：绘图与报告用表

以[实验总表](../02_Experiments/all_results.xlsx)为准。[逐运行明细](../02_Experiments/all_results.csv)共 592 条，其中 128 条复用已有计算，并非 592 次独立训练。[覆盖率表](../02_Experiments/coverage.csv)的 6 个阶段均无缺项。独立重测的效率结果另见总表。

| 用途 | 工作表 | 取数说明 |
|---|---|---|
| 主对比 | `main` | 6 个模型 × 4 个数据集 × 4 个步长，共 96 组，种子 2021 |
| 消融与稳定性 | `ablation`、`multi_seed` | 区分模块开关与四种模型组合；后者的三种子统计覆盖 64 个配置，种子为 2021、2022、2023 |
| 窗口敏感性 | `sensitivity` | DLinear 与 MS-MixLinear，输入长度 96、192、336、512，共 128 组 |
| 频域损失 | `freq_loss` | 16 组配对，比较开启前后指标 |
| 效率 | `efficiency` | 96 组独立重测，取参数量、平均每轮耗时和峰值显存，不混入早期 CPU 日志 |
| 预测曲线与失败案例 | `handoff` | 160 条[自检记录](../02_Experiments/handoff_check.csv)仅用于定位文件。另取预测和真值数组，按[样本与变量顺序](../02_Experiments/sample_order/)对齐 |

固定输入长度 336、种子 2021，在 4 个数据集 × 4 个预测步长的 16 组对比中，MS-MixLinear 相比 DLinear 有 11 组 MSE 更低、13 组 MAE 更低。多种子结论须另查消融表。详见[实验口径](../02_Experiments/task5_notes.md)与[文件交接](../02_Experiments/task5_handoff.md)。

## 早期复现实验（单独引用）

[原论文表格](../paper_table2.csv)仅作背景参照，不混入本组实测。

1. **2 号基线复现（48 / 64 组完成）**
   - 说明与环境：[02_Experiments/baselines/README.md](../02_Experiments/baselines/README.md)
   - 汇总结果：[02_Experiments/baselines/logs/results.csv](../02_Experiments/baselines/logs/results.csv)
   - 范围与硬件：`Linear`、`DLinear`、`NLinear` 在 `ETTh1`、`ETTh2`、`ETTm1`、`Weather` × `{96, 192, 336, 720}`（`seq_len=336`，`seed=2021`，Apple M5 Pro CPU）；`Autoformer` 共 16 组仅完成 1 组快速冒烟验证，完整结果见上方主表。
2. **3 号 `DLinear` vs `DLinear_A` 对比与拆解消融（52 组）**
   - 对比简表：[task3_dlinear_vs_dlinear_a.md](task3_dlinear_vs_dlinear_a.md)
   - 原始明细：[task3_dlinear_vs_dlinear_a_raw.csv](task3_dlinear_vs_dlinear_a_raw.csv)
   - 阶段总结：[04_Report/Task3_ImproveA_Summary.md](../04_Report/Task3_ImproveA_Summary.md)
   - 范围与硬件：RTX 5060 GPU，单种子 `2021`（含额外补充数据集 `ETTm2`，主表对外汇报仍以大纲规定的 4 个数据集为准）。
