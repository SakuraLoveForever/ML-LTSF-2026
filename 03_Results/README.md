# 实验结果索引

本目录汇总各阶段已完成的实测记录。统一硬件全量实验已接入，结果见 `02_Experiments/all_results.xlsx`，可视化材料见 `02_Experiments/experiment_handoff.md`。**所有论文原表数字（见 [paper_table2.csv](../paper_table2.csv)）仅作背景参照，不得写入本组实测结果列。**

## 已有阶段性结果

1. **2 号基线复现（48 / 64 组完成）**
   - 说明与环境：[02_Experiments/baselines/README.md](../02_Experiments/baselines/README.md)
   - 汇总结果：[02_Experiments/baselines/logs/results.csv](../02_Experiments/baselines/logs/results.csv)
   - 范围与硬件：`Linear`、`DLinear`、`NLinear` 在 `ETTh1`、`ETTh2`、`ETTm1`、`Weather` × `{96, 192, 336, 720}`（`seq_len=336`，`seed=2021`，Apple M5 Pro CPU）；`Autoformer` 共 16 组仅完成 1 组快速冒烟验证，完整配置待统一 GPU 补齐。
2. **3 号 `DLinear` vs `DLinear_A` 对比与拆解消融（52 组）**
   - 对比简表：[task3_dlinear_vs_dlinear_a.md](task3_dlinear_vs_dlinear_a.md)
   - 原始明细：[task3_dlinear_vs_dlinear_a_raw.csv](task3_dlinear_vs_dlinear_a_raw.csv)
   - 阶段总结：[04_Report/Task3_ImproveA_Summary.md](../04_Report/Task3_ImproveA_Summary.md)
   - 范围与硬件：RTX 5060 GPU，单种子 `2021`（含额外补充数据集 `ETTm2`，主表对外汇报仍以大纲规定的 4 个数据集为准）。

## 已接入结果（统一硬件全量实验）

以下记录已在同一块 GPU 上补齐（`main` 已支持 `--seed` 与 `true.npy` 导出），汇总表见 `02_Experiments/all_results.xlsx`，实验记录见 `02_Experiments/experiment_notes.md`：

- **主对比全表**：6 个模型（`Autoformer`、`Linear`、`DLinear`、`NLinear`、`RLinear`、`MS_MixLinear`）× 4 个数据集 × 4 个预测步长；
- **消融与多种子**：`DLinear` → `+A` → `+B` → `+A+B`（`2021/2022/2023` 均值 ± 标准差）；
- **窗口敏感性与效率对比**：`seq_len ∈ {96, 192, 336, 512}`，以及同硬件下参数量、单 Epoch 耗时（s/epoch）与峰值显存；
- **交接字段与文件**：记录数据集、预测长度、模型、开关、种子、MSE、MAE、参数量、训练耗时、峰值显存、代码提交号、日志路径，以及移交可视化环节的 `pred.npy` 与 `true.npy`。
