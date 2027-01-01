# ML-LTSF-2026

机器学习课程项目。复现 LTSF-Linear，并研究可逆实例归一化、多尺度分解、频域滤波和残差门控跨通道混合组成的轻量模型 **MS-MixLinear**。

## 第七组 · 最终提交

[提交材料索引](06_Submission/README.md) · [27 页报告 PDF](06_Submission/01_课程报告/MS-MixLinear_课程报告.pdf) · [Word 原稿](06_Submission/01_课程报告/MS-MixLinear_课程报告.docx) · [修改说明](06_Submission/01_课程报告/教师意见修改说明.pdf) · [汇报 PPTX](06_Submission/04_课堂汇报/slides.pptx) · [演示 PDF](06_Submission/04_课堂汇报/slides.pdf)

报告附录 C、D 汇总原论文复现偏差和三种子消融增益。图表、逐项对照与补充脚本见 [实验材料](06_Submission/02_实验图表/) 和 [复现说明](06_Submission/03_复现代码/README.md)。下方保留课堂汇报前的阶段资料。

## 阶段报告与主要结果

- 课程报告：[Word](04_Report/course_report_2026-12-15.docx) · [PDF](04_Report/course_report_2026-12-15.pdf) · [Markdown](04_Report/course_report.md) · [课堂汇报逐页稿](05_Presentation/汇报逐页文稿.md)
- 实验资料：[实验总表](02_Experiments/all_results.xlsx) · [逐运行明细](02_Experiments/all_results.csv) · [实验口径](02_Experiments/task5_notes.md)
- 科研图：[消融增益](03_Results/figures/01_ablation.png) · [精度–速度](03_Results/figures/02_accuracy_speed.png) · [窗口敏感性](03_Results/figures/03_lookback.png) · [主对比误差](03_Results/figures/04_main_comparison.png) · [ETTh2 原始观测](03_Results/figures/05_observed_change.png) · [频域损失配对](03_Results/figures/06_frequency_loss.png)

主对比共 96 组，包含 6 个模型、4 个数据集及 4 个预测步长。输入长度为 336，种子为 2021。相对 DLinear，MS-MixLinear 在 16 组的 11 组降低 MSE、13 组降低 MAE。三种子消融中，完整模型在 16 组的 12 组降低平均 MSE。两套统计各有固定实验范围。

| 预测 96 步 | DLinear MSE | MS-MixLinear MSE | DLinear 秒 / 轮 | MS-MixLinear 秒 / 轮 |
| --- | ---: | ---: | ---: | ---: |
| ETTh2 | 0.29010 | 0.34472 | 0.46 | 1.29 |
| Weather | 0.17417 | 0.16383 | 4.05 | 11.11 |

MSE 取正式总表 `main` 页。耗时取 `efficiency` 页 RTX 5080 独立重测的最后一轮。ETTh2 / 96 是相对 DLinear 退化比例最大的配置，MSE 上升 18.83%。[观测案例](03_Results/figures/observation_case.json)另行记录 HUFL 的小时变化，分析范围为真实观测。其与模型窗口误差的关系仍待正式逐窗口预测核验。

## 准备环境与数据

```bash
python -m venv .venv
# 激活 .venv 后运行
python -m pip install numpy pandas matplotlib openpyxl
```

绘图依赖 Excel 读取库 `openpyxl` 及已安装的中文字体。支持 Microsoft YaHei、Noto Sans CJK SC、SimHei 和 PingFang SC，也可以通过 `--font` 指定字体文件。运行 GPU 实验时使用与显卡和驱动匹配的 PyTorch 版本。

六张图只需仓库中的正式总表、ETTh2 样本索引，以及 `dataset/ETTh2.csv`。CSV 可从 [ETT 官方目录](https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small) 获取，脚本会校验 [SHA256SUMS](02_Experiments/baselines/SHA256SUMS) 中的哈希。四个基准数据集的完整来源和时间切分见[基线说明](02_Experiments/baselines/README.md)。

## 重绘报告图表

```bash
python scripts/plot_task6.py
```

命令生成六张 300 dpi PNG 及 `observation_case.json`，默认输出到 `03_Results/figures/`。图 1–4 和图 6 使用正式总表，图 5 使用原始 ETTh2 观测。可用 `--dataset-root` 指定 CSV 所在目录，用 `--out-dir` 指定输出位置。图表数据、样本选取规则和来源见[结果索引](03_Results/README.md)。

训练与绘图有独立入口。训练环境见 [requirements.txt](requirements.txt)，批量实验和汇总见 [run_benchmark.py](scripts/run_benchmark.py)、[parse_results.py](scripts/parse_results.py) 和[实验说明](02_Experiments/task5_notes.md)。

## 项目目录

| 位置 | 内容 |
| --- | --- |
| [00_Project](00_Project/) | 分工、交接、验收 |
| [01_Literature](01_Literature/) | LTSF-Linear、RLinear、MoLE 论文精读 |
| [02_Experiments](02_Experiments/) | 实验协议、总表、样本顺序和变量信息 |
| [03_Results](03_Results/README.md) | 图表、失败案例记录和早期复现结果 |
| [04_Report](04_Report/) | 课程报告与阶段报告 |
| [05_Presentation](05_Presentation/) | 汇报逐页稿与答辩手册 |
| [models](models/) / [layers](layers/) | 模型与 RevIN 等组件 |
| [scripts](scripts/) / [run_longExp.py](run_longExp.py) | 批量实验、指标汇总、可视化及训练入口 |

核心实现见 [DLinear_A](models/DLinear_A.py)、[DLinear_B](models/DLinear_B.py)、[RLinear](models/RLinear.py) 和 [MS_MixLinear](models/MS_MixLinear.py)。项目基于 [cure-lab/LTSF-Linear](https://github.com/cure-lab/LTSF-Linear) 的 `0c113668a3b88c4c4ee586b8c5ec3e539c4de5a6` 提交，保留 Apache-2.0 [LICENSE](LICENSE)。协作约定见 [CONTRIBUTING.md](CONTRIBUTING.md)。
