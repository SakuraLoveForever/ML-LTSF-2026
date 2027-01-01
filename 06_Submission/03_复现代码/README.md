# 复现说明

本目录是运行入口。source 取自课程仓库 fa82ac3，包含模型、训练入口、实验脚本、测试、论文笔记与统一实验明细。[组内原始工作表](../../02_Experiments/all_results.xlsx) 位于仓库根目录的 02_Experiments。正式表来自既有实验。文中补充训练的逐轮数据另存为 cpu_history.csv。

## 从仓库准备复现目录

在仓库根目录执行下列命令，生成独立的实验快照。请使用空的 source 目录。模型、原始结果与数据校验值复用本仓库的 fa82ac3 版本。

```bash
cd 06_Submission/03_复现代码
git -C ../.. archive --format=zip --output=06_Submission/03_复现代码/snapshot.zip fa82ac3d6d1aedbc2cbc22b5f18a0ceb76e2719e
python -m zipfile -e snapshot.zip source
```

## 1　核对已有结果

从本文件所在目录运行。使用独立 Python 环境，建议 Python 3.12。模型核心依赖由 source/requirements.txt 固定，复核数字需 openpyxl，中文绘图可选用微软雅黑或 Noto Sans CJK SC。CPU 包可以执行补充实验。

```bash
python -m pip install -r source/requirements.txt
python -m pip install openpyxl
python audit.py
```

audit.py 检查 592 条任务的唯一性、复用量、主表和三种子工作表。统计明细写入 generated。单项开关以同任务、同输入长度、同初始学习率、同批量和同种子配对。每对只切换一个模块。正百分数表示误差降低。表格中的三位开关依次为 RevIN、多尺度、频域滤波，b1 代表启用通道分支。Excel 打开 CSV 会自动去掉某些前导零，按 run_id 或 arm_initial / arm_final 可核对完整标识。

## 2　下载数据并检查原始划分

```bash
python obtain.py ETTh1.csv ETTh2.csv ETTm1.csv weather.csv
python weather_stats.py
python figures.py
```

obtain.py 从 ETT 官方仓库和 Weather 公开基准镜像下载四个文件到 dataset，按首次小组运行的 SHA-256 逐个比对。如果只复核第 6 节，只需 ETTh2.csv 和 weather.csv。公开来源及时间切分可查 source/02_Experiments/baselines/README.md。若公开镜像版本发生变化，需使用原 SHA256SUMS 对应的数据。

weather_stats.py 核对 Weather 的四份测试起点表、训练段气象相关性和各段统计量，并在 8 种时间分支组合上做单开关配对。figures.py 生成架构、窗口、频率、对比、消融、效率和气象分析图。

## 3　复核补充实验

下列命令会实际训练，CPU 可能耗时数小时。第二个位置参数为计算线程数。只研究统计表时可直接使用随附的 cpu_metrics.csv 和 cpu_history.csv。

```bash
python supplement.py Weather 2 MS Unit A NoFilter NoRevIN DLinear
python supplement.py ETTh2 6 DLinear MS
python supplement.py ETTh2 4 Autoformer
python interpret.py weather ett metrics
python derivatives.py
python disjoint.py
python extra_plots.py
```

- Weather 以 2021、2022、2023 三个种子分别运行。MS 为完整模型，Unit 用相同投影、乘数固定为 1，A 为关闭通道分支，NoFilter 和 NoRevIN 只关闭对应组件。ETTh2 案例使用种子 2021。两者均为历史 336 步、预测 96 步，补充结果单列。
- 每轮用完整验证集选取最佳轮次。线性模型按正式配置设置批量和学习率，Autoformer 补充实验以批量 8 在 CPU 上运行。每个模型的逐轮损失和摘要存入 supp。再次执行会跳过已有摘要的训练。需要重新训练时可用一份新的独立目录。
- 预测与真实值以训练集标准化尺度保存。解释脚本核对误差、目标时间和权重，生成单窗口曲线、气温列误差、门控和敏感度数据。最大误差窗口先按全部变量整体 MAE 排序，再在选定窗口中取 MAE 最大的通道。数值可能受运行环境和浮点运算顺序影响。
- derivatives.py 用双精度核验 DLinear 等效矩阵及通道修正项的局部导数。图 9 为雅可比绝对值的均值，图 12 为 DLinear 可训练权重。ETTh2_effective.csv 是将滑动平均一并折入后的等效矩阵。
- 代码脚本目录保留源数据校验和与运行编号。原机器的日志、权重和预测路径用于关联配置。压缩包收录必要的曲线取值、统计量和模型参数摘录。完整中间数组与权重可在本机生成。

## 4　原模型与统一实验

```bash
cd source
python -m unittest discover -s tests
python test_task3_smoke.py
python scripts/run_benchmark.py --phase main --dataset-root ../dataset --out-root ../runs --dry-run
```

去掉 --dry-run 后会运行主实验。其余阶段可选 ablation、seeds、switches、freqloss、sensitivity。正式效率实验在独占 GPU 上用 efficiency 阶段串行进行，输出目录须单独设置。汇总器采用 scripts/parse_results.py，将新日志写到独立目录，保留原表供比较。完整配置及入口参数见 source/02_Experiments/task5_notes.md 与各脚本的 --help。

## 5　数据表索引

| 表名 | 内容 |
|---|---|
| comparison、stepwise、module_pairs、factorial | 模型对比、逐项开关、成对消融和 64 组背景对照 |
| three_seeds、efficiency、lookback | 三次均值与样本标准差、独立效率重测、回看长度 |
| weather_split、weather_correlations、weather_windows | 按时间分段的列统计、气象相关性、1 月与 7 月窗口 |
| cpu_metrics、cpu_history | 另行训练的测试指标和逐轮损失 |
| weather_gates、weather_input_weights、weather_output_weights、weather_jacobian | 门系数、两层通道投影及平均绝对偏导 |
| weather_channel_errors、Weather_curve | 各变量全测试段误差和第一个气温窗口 |
| weather_disjoint | 每隔 96 步抽取的 109 个不重叠测试目标，复核重叠计分的影响 |
| ETTh2_errors、ETTh2_curve | 逐窗口误差及最大误差局部曲线 |
| ETTh2_Trend、ETTh2_Seasonal、ETTh2_effective | 两路线性权重及两路合并的映射，行对应预测步 |

源代码基于 [LTSF-Linear](https://github.com/cure-lab/LTSF-Linear) 的 Apache-2.0 版本。原始作者声明、许可证与上游说明见 source/LICENSE 与 source/README.upstream.md。


## 6　复核附录 C、D

在本目录执行 `python appendix.py`。程序直接读取 source/paper_table2.csv 和 source/02_Experiments/all_results.csv，向 generated 输出 baseline_reproduction.csv、ablation_gain.csv 和 ablation_gain.png。沿用本组的四种预测长度和 2021、2022、2023 三个种子。

复现表的 delta 为本组值减原表公布值。消融表的 reduction_pct 为 100 × (1 − 变体三种子平均 MSE / DLinear 三种子平均 MSE)。paired_wins 统计相同种子下变体优于 DLinear 的次数，delta_2021 等字段为变体减基线。
