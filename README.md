# ML-LTSF-2026

机器学习课程小组项目：基于 LTSF-Linear 的长时序预测复现与轻量化多尺度跨通道改进（`MS-MixLinear`）。

## 当前进度（2026-12-13）

[PR #9](https://github.com/SakuraLoveForever/ML-LTSF-2026/pull/9) 已合入 `main`。**6 号可以开始绘制对比图并整合报告。** [实验总表](02_Experiments/all_results.xlsx) 包含主对比、消融、窗口敏感性和效率结果；各图的数据来源见[结果索引](03_Results/README.md)。

固定输入长度 336、种子 2021，在 4 个数据集 × 4 个预测步长的 16 组对比中，MS-MixLinear 相比 DLinear 有 11 组 MSE 更低、13 组 MAE 更低。这是单种子结果，不代表稳定提升。三种子消融见总表的 `multi_seed` 页。

- **1 号（总控与理论）**：完成三篇论文精读、报告初稿、实验规范、答辩逐页文稿与问答手册，已合入 2/3/4 号分支并补齐 `--seed` 与 `true.npy` 导出。
- **2 号（基线复现）**：完成 `run_baselines.py`、数据集校验 `SHA256SUMS` 与 48 组线性基线复现（Apple M5 Pro CPU）；`Autoformer` 的 16 组结果见 5 号主表。
- **3 号（改进 A）**：实现 `DLinear_A`（`RevIN` + 多尺度滑动平均分解 + `rFFT` 频域去噪）并完成 52 组实测对比与消融（RTX 5060，单种子 `2021`）。
- **4 号（改进 B 与集成）**：实现 `DLinear_B`（残差门控跨通道混合）、`RLinear` 与集成模型 `MS_MixLinear`，并附模型单测。
- **5 号（系统实验）**：[批量调度](scripts/run_benchmark.py)与[结果汇总](scripts/parse_results.py)已合入，主对比覆盖 6 个模型共 96 组。详见[实验说明](02_Experiments/task5_notes.md)。
- **6 号（绘图与报告）**：先用总表制作统计图；预测曲线和逐样本误差分析需向 5 号取得配对的 `pred.npy`、`true.npy`，按[交接说明](02_Experiments/task5_handoff.md)核对样本与变量顺序。
- **7 号（汇报）**：可先更新结果页，待 6 号图表与失败案例定稿后组织排练。

## 核心新增模型与入口

- 共享归一化层：[layers/revin.py](layers/revin.py)
- 改进 A：[models/DLinear_A.py](models/DLinear_A.py)（开关 `--use_revin`、`--use_multiscale`、`--ms_kernels`、`--use_freq_filter`、`--freq_cutoff_ratio`）
- 改进 B 与强基线：[models/DLinear_B.py](models/DLinear_B.py)（开关 `--use_chmix` / `--disable_chmix`）、[models/RLinear.py](models/RLinear.py)
- 终版集成模型：[models/MS_MixLinear.py](models/MS_MixLinear.py)（支持同时通过上述开关独立控制 A/B 子模块，并在 [run_longExp.py](run_longExp.py) 自动记录开关与 `--seed` 到 `des`）
- 统一训练入口：[run_longExp.py](run_longExp.py)（已支持 `--seed`，测试阶段同时导出 `pred.npy` 与 `true.npy`）

## 环境依赖与常用命令

- **依赖文件说明**：
  - [requirements.txt](requirements.txt)：通用精简核心依赖（`torch`、`numpy`、`pandas`、`scikit-learn`、`matplotlib`），优先使用。
  - [requirements_task3.txt](requirements_task3.txt)：3 号在 Windows + RTX 5060（`torch==2.11.0+cu128`）环境导出的完整依赖清单，仅作环境对照参考。
- **数据准备**：向 2 号获取标准 CSV 放入 `./dataset/`，并在根目录校验 [02_Experiments/baselines/SHA256SUMS](02_Experiments/baselines/SHA256SUMS)。
- **代码测试与运行示例**：

```bash
# 模型单测与 A+B 消融还原检查
python -m unittest discover -s tests
python test_task3_smoke.py

# 基线批量复现（2 号脚本）
python run_baselines.py --help

# DLinear vs DLinear_A 基准脚本（3 号脚本）
python -u scripts/run_task3_benchmark.py
```

## 材料与结果导航

- **项目管理与规范**：[分工与验收](00_Project/handoff.md) · [协作规则](CONTRIBUTING.md) · [实验规范](02_Experiments/protocol.md)
- **论文精读**：[LTSF-Linear 精读](01_Literature/01_LTSF-Linear精读.md) · [RLinear 精读](01_Literature/02_RLinear精读.md) · [MoLE 精读](01_Literature/03_MoLE精读.md)
- **实验与结果索引**：[结果总览](03_Results/README.md) · [基线复现说明](02_Experiments/baselines/README.md) · [Task-3 对比表](03_Results/task3_dlinear_vs_dlinear_a.md) · [Task-3 总结](04_Report/Task3_ImproveA_Summary.md)
- **报告与汇报**：[课程报告初稿](04_Report/course_report.md) · [汇报逐页文稿](05_Presentation/汇报逐页文稿.md) · [答辩问答手册](05_Presentation/QA_handbook.md) · [原始项目说明](README.upstream.md)

## 代码来源

基于 [cure-lab/LTSF-Linear](https://github.com/cure-lab/LTSF-Linear)，提交 `0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6`，保留 Apache-2.0 [LICENSE](LICENSE)。其余理论对照文献信息见 [sources.json](01_Literature/sources.json)。
