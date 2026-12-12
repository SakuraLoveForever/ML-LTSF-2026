# 5 号实验记录（系统实验 & 消融评测）

对应分工：5 号，负责统一硬件上的批量实验、结果汇总与交付。
数值结论以 `02_Experiments/all_results.xlsx` 为准，本文记录配置、口径与运行中发现并修掉的问题。

## 1. 环境

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5080 (16 GB)，驱动 CUDA 13.1 |
| Python | 3.12.10（`E:\ml-ltsf-venv`）|
| PyTorch | 2.8.0+cu128 |
| NumPy | 2.0.2 |
| 数据 | `dataset/{ETTh1,ETTh2,ETTm1,weather}.csv` |

数据集不用向 2 号索取，按 `02_Experiments/baselines/README.md` 给的公开来源下载，
再用仓库内的 `02_Experiments/baselines/SHA256SUMS` 校验，4 个文件全部 MATCH。

PyTorch 的 CUDA wheel 来自南京大学镜像 `mirror.nju.edu.cn/pytorch/whl/cu128`；
PyPI 上的同名 wheel 是 CPU 版，装上后 `torch.cuda.is_available()` 为 False。

## 2. 冻结设置

| 项目 | 设置 |
|---|---|
| 数据集 | ETTh1、ETTh2、ETTm1、Weather |
| 主对比输入长度 | seq_len = 336 |
| 预测长度 | 96、192、336、720 |
| 主对比模型 | Autoformer、Linear、DLinear、NLinear、RLinear、MS-MixLinear |
| 消融阶梯 | DLinear → +A → +B → +A+B |
| 开关网格 | (revin, multiscale, freq_filter) 的 2³ 组合，另加两组通道混合 |
| 频域损失 | 单独一组，与不开频域损失的同一配置配对比较 |
| 多种子 | 消融阶梯跑 2021、2022、2023，报均值 ± 标准差 |
| 敏感性 | seq_len ∈ {96, 192, 336, 512}，独立实验，不混入主对比 |

各数据集的 batch size 与学习率沿用官方 `scripts/EXP-LongForecasting/Linear/*.sh` 与 2 号基线表：

| 数据集 | batch | lr | 切分 |
|---|---|---|---|
| ETTh1 | 32 | 0.005 | 12/4/4 个月 |
| ETTh2 | 32 | 0.05 | 12/4/4 个月 |
| ETTm1 | 8 | 0.0001 | 12/4/4 个月 |
| Weather | 16 | 0.0001 | 70/10/20 |

Autoformer 统一 lr 0.0001、batch 32。训练轮数 10、早停 patience 3、`individual=0`（共享权重）。
标准化器只在训练集拟合，指标在标准化尺度上计算。

## 3. 指标口径

- **MSE / MAE**：测试集上的均方误差与平均绝对误差，标准化尺度。
- **参数量**：可训练参数个数，`exp/exp_main.py` 打印后写进 `meta.json`。
- **单 Epoch 耗时**：日志里 `Epoch: n cost time: x` 的平均值。计时范围是训练循环本身
  （含数据读取与前反向），不含验证与测试；第 1 个 epoch 还含 CUDA 预热。
  因此效率页签同时给 `s_per_epoch_mean`（各 epoch 平均）与 `s_per_epoch_last`（最后一个
  epoch，即稳态值），跨模型比较应以 `s_per_epoch_last` 为准。
- **峰值显存**：`torch.cuda.max_memory_allocated()`；`peak_vram_reserved_mb` 是含缓存分配器的口径。
- **相对降低**：`(基线 MSE − 改进 MSE) / 基线 MSE × 100%`，分母统一用本组 DLinear 基线。
- **标准差**：主表给样本标准差（ddof=1），同时给总体标准差（ddof=0）以明确约定。

## 4. 运行中发现并修掉的问题

这一节记录的是实际让实验跑错或跑不动的问题，不是预防性建议。

### 4.1 去重键漏了模型架构（会让主对比表整列串值）

调度器最初只用模块开关做去重。Linear、DLinear、NLinear、RLinear、Autoformer 的有效开关完全相同
（`r0m0f0c0`），于是被判成同一配置互相顶替：冒烟日志里 `ablation_DLinear` 直接复用了 Linear 的
MSE（0.37474915385246277，完全相同）。

修法是引入 `arch_identity()`，区分模型族：Linear / NLinear / RLinear / Autoformer 各自独立，
DLinear / DLinear_A / DLinear_B / MS-MixLinear 按有效开关归到 `DLinearFam:r:m:f:c`。
修完后五个模型给出不同结果，且与 2 号交接文档里的论文参考值吻合（Linear 0.37475、
NLinear 0.37370、DLinear 0.38414）。

### 4.2 去重合并的等价性

`tests/test_equivalence_init.py` 证明 DLinear / DLinear_A / DLinear_B 与对应开关组合的 MS-MixLinear
在同种子下连随机初始化顺序都逐位相同（`state_dict` 键集合与每个张量 `torch.equal` 全过，
forward 输出 `torch.equal` 也过）。合并计算因此安全省算力，不改变数值。

### 4.3 显存读数是假的

原实现把 `nvidia-smi` 的 MiB 数值又除了一次 1024，4151 MiB 被记成 4.5 MB。
改为只用 `torch.cuda.max_memory_allocated()`，另加 `max_memory_reserved()`。

### 4.4 训练与测试的前向调用不一致

`exp/exp_main.py` 训练分支在非 AMP 时给非 Linear 模型多传了一个 `batch_y` 参数，
与验证/测试分支的 4 参数调用不一致。已统一。

### 4.5 解析脚本实跑才暴露的崩溃

`parse_results.py` 之前只编译通过、没实跑过。实跑后 `coverage.csv` 直接抛
`AttributeError: 'list' object has no attribute 'get'`：`write_csv` 用 `DictWriter` 写列表行。
已改为按行类型分流。

### 4.6 批处理包装脚本的参数透传

`run_benchmark.bat` 用 `%*` 拼参数，但 cmd 的 `shift` 不改变 `%*`，阶段名会被传两次。
改为逐个收集参数。

### 4.7 并发引入的 `index.json` 竞态

并行写索引会丢条目。调度器改为先按配置签名分组再调度，保证同一份计算只训练一次，
并在写索引时加锁。

### 4.8 显卡占用记录没有真正落盘

设计里本来让每次运行记录开跑瞬间的显卡利用率与显存占用，写进 `meta.json` 的
`gpu_context`，这样"计时被别的进程干扰"这件事可以直接从数据看出来，不用靠推测。
但审计 91 个已完成的 `meta.json` 时发现：**没有一个带 `gpu_context` 字段**。

原因是跑批进程 17:10 启动，而写入该字段的改动 17:24 才落到磁盘上，运行中的解释器
拿到的还是旧代码。精度结论不受影响（并发实测逐位一致，见第 5 节，显卡争抢只影响耗时
不影响数值），但这说明"让污染可见"的机制当时并没有生效。现已补上：`meta.json` 里
`gpu_context` 记录开跑瞬间、`gpu_context_end` 记录跑完瞬间，两次读数都进效率页签。

### 4.9 汇总会抢在 Autoformer 之前跑

守护脚本原本等的是 Pass A（线性族模型）那个 python 进程退出，但扫描脚本在 Pass A 结束后
才会启动 Pass B（Autoformer）。于是汇总步骤会在 Autoformer 还在跑的时候插进来：
效率表在有 transformer 抢显存的情况下测出来，而且总表里一个 Autoformer 的行都没有。

修法是把"等待条件"从"某个 python 进程退出"改成"整轮扫描结束"：等扫描脚本进程与
所有 `run_benchmark.py` 进程都不在了才开始汇总。

### 4.10 效率阶段用 10 轮训练太贵

效率阶段原本也按 10 轮 + 早停跑完，只为了拿到单 epoch 耗时，代价与整轮精度实验相当。
改成**计时探针**：每个模型固定跑 2 轮，取最后一个 epoch 的耗时作为稳态值。
2 轮是能给出稳态值的最小轮数（第 1 轮含 CUDA 预热，第 2 轮才是稳态）。

### 4.11 重跑"全部阶段"会顺手把 Autoformer 拉进并发池

重跑失败项时如果直接用 `--phase all`（不带 `--models`），主对比阶段会包含 Autoformer，
它会被调度器和 5 路轻量模型放进同一张卡。Autoformer 单次占约 2.1 GB 显存，其余模型约
20 MB，两者同时跑既慢又可能爆显存。重跑命令固定带上
`--models Linear DLinear NLinear RLinear MS_MixLinear`，Autoformer 单独一条通道。

### 4.12 样本顺序导出把四个步长写成了同一个样本数

`scripts/export_sample_order.py` 里样本数按 `len(block) - seq_len - max(horizons) + 1` 算，
`max(horizons)` 是 720，于是 pl=96/192/336 的 `sample_order_*.csv` 全都只有 2161 行
（720 那档的行数），而对应的 `pred.npy` 是 2785/2689/2545 行。
结果就是 6 号按 `sample_index` 去对齐曲线时，短步长的三个数据集会把时间戳整体错位。

改成按每个 `pred_len` 单独算样本数（数据加载器本来就是 `len - seq_len - pred_len + 1`），
重新导出后行数与数组第一维完全对上。

### 4.13 加了交接自检脚本，避免这类错位再溜过去

新增 `scripts/check_arrays.py`：把每个关键运行的 `pred.npy`/`true.npy`/`checkpoint.pth`
逐个打开核对，检查

- 权重与两个数组文件是否存在；
- 数组形状是不是 `[样本, pred_len, 通道]`，`pred_len` 与记录是否一致；
- `sample_order_<ds>_sl<x>_pl<y>.csv` 的行数是不是等于数组的样本数；
- 通道数是不是等于 `variables_<ds>_sl<x>.json` 里的变量个数。

修完 4.12 后跑一遍：94 个关键运行，0 个问题，结果写到
`02_Experiments/handoff_check.csv`。这个脚本也接进了收尾流程，交付前会自动跑一次。

## 5. 并发安全性的实测结论

并发是否改变数值，直接决定加速比能不能用。实测三个模型的串行与并发结果逐位一致：

| 模型 | 串行 MSE | 并发 MSE |
|---|---|---|
| Linear (ETTh1/96) | 0.37474915385246277 | 0.37474915385246277 |
| MS-MixLinear (ETTh1/96) | 0.3744763731956482 | 0.3744763731956482 |
| Autoformer (ETTh1/96) | 0.4711669981479645 | 0.4711669981479645 |

MS-MixLinear 做了 3 路并发、Autoformer 做了与 2 个轻量任务并发，结果全部逐位相同。
因此调度器支持 `--workers N` 并发，数值不受影响，只有耗时受影响。

Autoformer 单次训练占约 2.1 GB 显存，其余模型约 20 MB，所以调度器给 Autoformer 单独一条通道，
保证同一张卡上最多一个 Autoformer。

## 6. 效率表的独立重测

`protocol.md` 要求跨模型效率对比在同一硬件、同一运行设置下重新测量，2 号的 CPU 日志不能混入。
调度器因此有独立的 `efficiency` 阶段：串行、独占一张卡、输出到单独的 runs root，
汇总时用 `parse_results.py --efficiency-root <目录>` 替换效率页签。

每次运行还会记录开跑瞬间的显卡占用（`gpu_utilization_pct`、`gpu_memory_used_mb`），
写在 `meta.json` 的 `gpu_context` 字段里，汇总表的效率页签也带这两列。
若计时期间显卡被别的进程占着，这两列会直接反映出来，不用靠推测。

## 7. 已知差异与保留项

1. **DLinear 在 ETTh1/96 的 MSE 为 0.38414，论文报告 0.375**，差 +0.00914。差异保留在结果表中，
   不做修改。`ablation` 页签的相对降低统一以本组 DLinear 基线为分母，因此不受论文值影响。
2. **`--freq` 的官方脚本差异**：官方 `scripts/EXP-LongForecasting/Linear/{ettm1,weather}.sh` 不传
   `--freq`（默认 `h`），而 2 号基线表与本方调度器用 `t`。查 `layers/Embed.py` 的
   `freq_map = {'h': 4, 't': 5, ...}` 后确认：`freq` 只改变时间嵌入的输入维度（4 vs 5），
   五个线性族模型的精度结果不受影响，只有 Autoformer 会受影响。本组统一用 `t`，
   并把 `freq` 记进 `meta.json` 与 spec 以便如实登记。
3. **`FEDformer/`、`Pyraformer/` 是上游拷贝目录**，仓库里没有任何 Python 文件引用它们。
   `FEDformer/utils/tools.py` 的 `np.Inf` 在 NumPy 2.x 下会在实例化 `EarlyStopping` 时抛异常，
   已单独作为任务卡提出，不在本次实验交付范围内。
4. **`models/DLinear_B.py` 在 `use_chmix=0` 时仍保留 `ChannelMix` 模块**，
   参数量比官方 DLinear 多 386。本组消融与开关网格未用到该组合，结论不受影响，
   已单独作为任务卡提出。

## 8. 复现

```bash
# 全量（断点续跑，中断后重跑同一条命令即可，已完成的配置直接复用）
scripts/run_benchmark.bat all

# 并发
scripts/run_benchmark.bat all --workers 5

# 效率表独立重测（串行，独占显卡）
scripts/run_benchmark.bat efficiency --out-root E:\ml-ltsf-eff

# 汇总
scripts\parse_results.py --runs-root E:\ml-ltsf-runs \\
  --extra-runs-root E:\ml-ltsf-runs-auto \\
  --efficiency-root E:\ml-ltsf-eff \\
  --out-dir 02_Experiments
```

Linux / macOS 用 `scripts/run_benchmark.sh`，参数一致。
交付内容与目录结构见 `02_Experiments/task5_handoff.md`。
