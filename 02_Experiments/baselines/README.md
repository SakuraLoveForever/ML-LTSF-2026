# 2 号交接说明 · 环境与基线复现

## 环境与复现实验

从 [LTSF-Linear 官方仓库](https://github.com/cure-lab/LTSF-Linear) 的 main 源码归档取得代码，保留上游 README 和许可证。本地实测环境为 Apple M5 Pro CPU、macOS arm64、Python 3.9.6 和 PyTorch 2.8.0。课程全量矩阵为 4 个模型 × 4 个数据集 × 4 个预测步长，共 64 组。使用多变量预测多变量、输入 336、预测 96/192/336/720、种子 2021、最多 10 轮及早停耐心值 3。训练、验证、测试切分和标准化沿用上游数据加载器。MSE 和 MAE 在上游标准化空间计算。s/epoch 是日志里训练轮耗时的平均值，验证、测试和绘图耗时另计。不同线程数及并行执行会影响本机耗时，跨模型效率对比需用同一硬件和运行设置重新测量。

在项目根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_baselines.py --models DLinear NLinear Linear --datasets ETTh1 --horizons 96
python run_baselines.py --logs 02_Experiments/baselines/logs
```

第二条运行命令执行完整矩阵。脚本按日志识别已完成的组合，同一日志目录可续跑。想重新计时可指定新的目录，例如 `--logs repeat_logs`。`python run_baselines.py --summarize` 可只更新汇总。脚本使用上游训练入口，PyTorch 检测到 CUDA 时使用 GPU。Autoformer 正式批量配置沿用仓库模型默认宽度 512、前馈宽度 2048，学习率设为 0.0001。线性组采用官方 DLinear 样例的分数据集学习率和批大小，三种模型统一使用该配置。上游样例对 Weather 使用默认学习率 0.0001。

兼容性改动位于 `utils/tools.py` 和 `layers/AutoCorrelation.py`，分别处理 NumPy 2 移除的 `np.Inf` 和 Autoformer 硬编码的 CUDA 索引张量。`exp/exp_main.py` 增加可训练参数量输出。

## 数据交接

根据仓库约定，原始 CSV 单独共享。解压数据包到仓库根目录，或从下面的来源将对应 CSV 保存到 `dataset/`。Weather 使用镜像中的原始文件。

| 文件 | 行数 | 变量数 | 采样间隔 |
| --- | ---: | ---: | --- |
| dataset/ETTh1.csv | 17,420 | 7 | 1 小时 |
| dataset/ETTh2.csv | 17,420 | 7 | 1 小时 |
| dataset/ETTm1.csv | 69,680 | 7 | 15 分钟 |
| dataset/weather.csv | 52,696 | 21 | 10 分钟 |

ETT 取自 [ETDataset 官方仓库](https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small)。Weather 使用 [公开基准数据镜像](https://huggingface.co/datasets/pkr7098/time-series-forecasting-datasets) 的 CSV，课程官方仓库指向 [Autoformer 基准数据目录](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy)。四份 CSV 均可用 Pandas 直接解析，数值列无空值。Weather 原文件有一次重复时间戳和一处 100 分钟间隔，保留原始顺序及数值以维持基准口径。在根目录运行 `shasum -a 256 -c 02_Experiments/baselines/SHA256SUMS` 可校验文件。

## 指标与论文核对

`paper_table2.csv` 收录 [Zeng 等，论文表 2](https://arxiv.org/abs/2205.13504) 中四种模型在目标数据集上的参考值。`02_Experiments/baselines/logs/results.csv` 包含实测状态、指标、参数量、轮数和平均耗时，同输入长度的条目同时计算「实测 − 论文」差值。论文附录 B 指明线性模型用 336 步而 Transformer 用 96 步，课程要求 Autoformer 也用 336 步，因此其论文指标仅作背景参考。

ETTh1、预测 96 步时，Linear 的 MSE 为 0.37475（论文 0.375），NLinear 为 0.37370（论文 0.374），DLinear 为 0.38414（论文 0.375，差值 +0.00914）。DLinear 的差异应保留在报告里，单次实验无法确定差异来源。

`Autoformer_ETTh1_336_96_smoke.log` 是 CPU 端到端验证，使用宽度 64、前馈宽度 128、训练 1 轮，其指标仅用于验证代码可运行。验收状态以正式矩阵汇总为准，`pending` 为尚无日志，`incomplete` 为尚无测试指标。

截至本次提交，正式实验已完成 48/64 组。Autoformer 的 CPU 快速验证已完成，MSE 0.50706，MAE 0.48395。完整配置的 Autoformer 本机尚无正式测试结果。
