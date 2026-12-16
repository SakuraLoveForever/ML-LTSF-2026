# 5 号交接说明（系统实验 & 消融评测）

本文件说明 5 号交付物在哪里、怎么用，以及绘图时需要的全部还原信息。
所有数值以 `02_Experiments/all_results.xlsx` 为准，本文件只讲结构与用法。

## 1. 交付物清单

| 交付物 | 位置 | 说明 |
|---|---|---|
| 批量运行脚本 | `scripts/run_benchmark.py` | 调度器，可断点续跑，可并发 |
| 包装脚本 | `scripts/run_benchmark.bat` / `scripts/run_benchmark.sh` | Windows / Linux 入口，跑完自动汇总 |
| 结果解析脚本 | `scripts/parse_results.py` | 日志 → CSV + XLSX |
| 样本顺序导出 | `scripts/export_sample_order.py` | 测试样本顺序与变量名 |
| 汇总总表 | `02_Experiments/all_results.xlsx` | 9 个页签，见下文 |
| 交接自检 | `scripts/check_arrays.py` | 核对权重/数组/样本顺序三者是否对得上 |
| 自检结果 | `02_Experiments/handoff_check.csv` | 每个关键运行一行 |
| 路径对照表 | [handoff_paths_relative.csv](handoff_paths_relative.csv) | 按 run_id 关联自检结果；将 binary_root 的两个来源目录分别映射到本机目录，再拼接对应的相对路径。复用记录指向原运行目录。数组与权重需另行获取。 |
| 逐运行明细 | `02_Experiments/all_results.csv` | 一行一次运行 |
| 失败/中断清单 | `02_Experiments/failures.csv` | 单独列出，未混入结果表 |
| 覆盖率核对 | `02_Experiments/coverage.csv` | 冻结矩阵逐格核对 |
| 原始日志 | `<runs_root>/<run_id>/run.log` | 每个 run 一个目录 |
| 单次配置 | `<runs_root>/<run_id>/config.json` | 完整命令行与全部开关 |
| 单次元数据 | `<runs_root>/<run_id>/meta.json` | 指标、耗时、显存、硬件 |
| 权重 | `<runs_root>/<run_id>/checkpoints/<setting>/checkpoint.pth` | 验证集选出的最优权重 |
| 预测数组 | `<runs_root>/<run_id>/results/<setting>/{pred.npy,true.npy}` | 标准化尺度 |
| 样本顺序 | `<runs_root>/sample_order/sample_order_<ds>_sl<x>_pl<y>.csv` | 还原曲线用 |
| 变量信息 | `<runs_root>/sample_order/variables_<ds>_sl<x>.json` | 变量名 + 标准化参数 |

## 2. 汇总总表页签

| 页签 | 内容 |
|---|---|
| `main` | 主对比：6 模型 × 4 数据集 × 4 步长 |
| `ablation` | DLinear → +A → +B → +A+B，含相对基线的降低百分比 |
| `multi_seed` | 种子 2021/2022/2023 的均值与标准差 |
| `sensitivity` | seq_len ∈ {96, 192, 336, 512}，独立实验 |
| `freq_loss` | 频域损失启用前后的配对对比 |
| `efficiency` | 参数量、单 Epoch 耗时、峰值显存 |
| `handoff` | 权重与预测数组的绝对路径 |
| `coverage` | 冻结矩阵逐格核对，列出缺失项 |
| `notes` | 冻结设置与指标口径 |

## 3. 6 号画图需要的三件东西

预测数组是标准化尺度，直接画只能得到标准化后的曲线。要还原到物理量并定位到具体时间点，需要配套下面两类文件。

### 3.1 数组布局

`pred.npy` / `true.npy` 的形状都是 `[样本数, pred_len, 通道数]`，通道顺序与 `variables_<ds>.json` 里的 `variables` 数组一致。

### 3.2 还原到物理单位

`variables_<ds>.json` 给出仅用训练集拟合的标准化参数：

```
physical = pred * std[channel] + mean[channel]
```

其中 `mean` / `std` 是长度为通道数的数组，按通道顺序对应。

### 3.3 定位到具体时间点

`sample_order_<ds>_sl<x>_pl<y>.csv` 每行一个测试样本：

| 列 | 含义 |
|---|---|
| `sample_index` | 样本在数组第几行 |
| `input_start` | 输入窗口第一行的时间戳 |
| `target_start` | 预测区间第一行的时间戳 |
| `target_end` | 预测区间最后一行的时间戳 |

即 `pred.npy[i]` 对应 `sample_index = i` 这一行的时间区间。这样失败时段可以直接映射回原始 CSV 的时间轴。

`sample_order_<ds>_sl<x>_pl<y>.csv` 的行数按该步长单独计算，等于 `len(测试集) - seq_len - pred_len + 1`，
与 `pred.npy` 的第一维严格相等（`scripts/check_arrays.py` 每次交付前都会核对一遍）。
因此不同步长用的是各自的文件，不要互相套用。

## 4. 交接内容

### 4.1 画图直接可用的组合

以下 6 个主对比模型 + 4 个消融臂保存了权重与预测数组：

- 主对比：Linear、NLinear、RLinear、Autoformer、DLinear、MS-MixLinear
- 消融臂：DLinear、DLinear+A、DLinear+B、DLinear+A+B

完整路径见 `all_results.xlsx` 的 `handoff` 页签。

### 4.2 复现曲线

```python
import json, numpy as np, pandas as pd

meta = json.load(open('variables_ETTh1_sl336.json', encoding='utf-8'))
mean = np.array(meta['scaler']['mean'])
std  = np.array(meta['scaler']['std'])

pred = np.load('pred.npy') * std + mean      # [N, pred_len, C]
true = np.load('true.npy') * std + mean
order = pd.read_csv('sample_order_ETTh1_sl336_pl96.csv')

target = meta['variables'].index('OT')       # 目标通道下标
print(pred[:, :, target].shape, order.shape)
```

### 4.3 交付前自己核对一遍

```bash
python scripts/check_arrays.py --runs-root E:\ml-ltsf-runs \\
  --extra-runs-root E:\ml-ltsf-runs-auto \\
  --sample-order-dir 02_Experiments/sample_order \\
  --out-csv 02_Experiments/handoff_check.csv
```

退出码 0 表示每个关键运行的权重、两个数组、样本顺序、变量名都对得上；
有问题会逐行打印原因并把结果写进 `handoff_check.csv`。

## 5. 复现实验

```bash
# 全量（断点续跑，中断后重跑同一条命令即可）
scripts/run_benchmark.bat all

# 只跑主对比
scripts/run_benchmark.bat main

# 只跑某个数据集的某个步长
scripts/run_benchmark.bat all --datasets ETTh1 --horizons 96

# 并发（GPU 空闲时线性族模型可以开到 4~5 路）
scripts/run_benchmark.bat all --workers 4

# 效率对比单独重测：串行、独占 GPU，输出到独立目录
scripts/run_benchmark.bat efficiency --out-root <效率目录>
```

Linux / macOS 用 `scripts/run_benchmark.sh`，参数一致。

## 6. 需要注意的两处口径

1. **效率表必须单独重测。** `efficiency` 页签的耗时要求同一硬件、同一运行设置下重新测量，2 号的 CPU 日志不能混进来。`parse_results.py --efficiency-root <目录>` 可以用一份独立重测目录替换效率页签。
2. **单种子结果不写成稳定提升。** 主对比是单种子（2021），多种子的均值±标准差只出现在 `multi_seed` 页签，覆盖消融阶梯。

## 7. 已知的数值差异

DLinear 在 ETTh1/96 上的 MSE 为 0.38414，论文报告值为 0.375，差 +0.00914。该差异保留在结果表中，不做修改；`ablation` 页签的相对降低百分比统一以本组 DLinear 基线为分母，因此不受论文值影响。
