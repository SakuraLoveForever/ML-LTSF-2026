# 3 号改进 A（`DLinear_A`）实现与交接说明

对应分支：`feat/improve-a`  
对应分工：3 号（输入归一化 + 多尺度/频域分解改进）

---

## 1. 改动文件清单

| 文件路径 | 类型 | 说明 |
| :--- | :--- | :--- |
| `layers/revin.py` | 新增 | 标准 `RevIN`（ICLR 2022）可逆实例归一化实现，支持 `norm`/`denorm` 与可学习仿射参数。 |
| `models/DLinear_A.py` | 新增 | 3 号改进模型 `Model(configs)`，含 `RevIN`、多尺度滑动平均分解与 `rFFT` 频域自适应去噪滤波，三模块均支持独立开关。 |
| `exp/exp_main.py` | 修改 | 导入并在 `model_dict` 中注册 `'DLinear_A'`（因名称包含 `'Linear'`，直接复用上游 `self.model(batch_x)` 分支）。 |
| `run_longExp.py` | 修改 | 新增 5 个 `DLinear_A` 命令行参数；补充 `if __name__ == '__main__':` 入口保护以避免 Windows 多进程加载报错。 |
| `test_task3_smoke.py` | 新增 | 形状、梯度、参数量、全关等价还原官方 `DLinear` 断言及 `Exp_Main` 注册自检脚本。 |
| `requirements_task3.txt` | 新增 | 3 号实测验证通过的 Python 3.10 + PyTorch (`cu128`) 环境依赖清单。 |
| `.gitignore` | 修改 | 追加 `.venv/`、`.idea/`、`checkpoints/`、`__pycache__/`，防止本地环境与缓存入库。 |

---

## 2. 模块结构、位置与公式定义

输入张量 $X \in \mathbb{R}^{B \times L \times C}$，输出张量 $\hat{Y} \in \mathbb{R}^{B \times T \times C}$：

1. **前置 `RevIN` 归一化**（`--use_revin 1`，位置：分解之前）  
   按实例沿时间维 $L$ 计算均值 $\mu_x$ 与标准差 $\sigma_x = \sqrt{\mathrm{Var}(X)+\epsilon}$（`detach` 不反传统计量梯度），做仿射归一化：
   $$\tilde{X} = \gamma \odot \frac{X - \mu_x}{\sigma_x} + \beta$$
   其中 $\gamma \in \mathbb{R}^{C}$ 初始化为 $1$，$\beta \in \mathbb{R}^{C}$ 初始化为 $0$。

2. **多尺度可学习滑动平均分解 `MultiScaleSeriesDecomp`**（`--use_multiscale 1`，位置：线性映射之前）  
   使用多组奇数核 `ms_kernels`（默认 `(13, 25, 49)`）分别做边界复制填充的平均池化 $\mathrm{MA}_{k_i}(\tilde{X})$，通过可学习参数 $z \in \mathbb{R}^{K}$（零初始化）经 Softmax 融合趋势项：
   $$w = \mathrm{Softmax}(z), \quad X_{\text{trend}} = \sum_{i=1}^{K} w_i \cdot \mathrm{MA}_{k_i}(\tilde{X}), \quad X_{\text{seasonal}} = \tilde{X} - X_{\text{trend}}$$
   当 `--use_multiscale 0` 时，自动回退为官方单窗口 `series_decomp(moving_avg)`。

3. **轻量 `rFFT` 频域自适应去噪滤波 `FrequencyDenoiseFilter`**（`--use_freq_filter 1`，位置：仅作用于 $X_{\text{seasonal}}$）  
   沿时间维做实数快速傅里叶变换，仅保留前 $F_c = \max(2, \lfloor (\lfloor L/2 \rfloor + 1) \cdot r \rfloor)$ 个低频分量（默认截断比例 $r = 0.5$）并乘以可学习实数增益 $g \in \mathbb{R}^{1 \times F_c \times 1}$（初始化为 $1$），逆变换回时域后通过标量门控 $s$（初始化为 `-2.0`，$\sigma(-2.0) \approx 0.119$）做残差融合：
   $$X_{\text{seasonal}}' = (1 - \sigma(s)) X_{\text{seasonal}} + \sigma(s) \cdot \mathrm{irFFT}\big(\mathrm{Trunc}_{F_c}(\mathrm{rFFT}(X_{\text{seasonal}})) \odot g\big)$$

4. **双支路线性映射 + 4 号对接插槽 + 后置 `RevIN` 反归一化**  
   沿时间维 $L \to T$ 分别经 `Linear_Seasonal`、`Linear_Trend`（支持 `--individual` 通道共享/独立两种模式）相加得规范化空间预测 $\tilde{Y} \in \mathbb{R}^{B \times T \times C}$。  
   - **给 4 号（`feat/improve-b`）的集成接口位置**：已在 `models/DLinear_A.py` 中明确标出 `# [Hook for Member 4]`，残差门控跨通道混合应插入在 **`Linear_Seasonal + Linear_Trend` 之后、`RevIN(mode="denorm")` 之前**，保证所有通道处于同一归一化量纲。
   - 最后执行 `RevIN(mode="denorm")` 还原原始物理量纲输出 $\hat{Y}$。

---

## 3. CLI 开关定义（支持独立消融）

| 参数 | 默认值 | 含义 |
| :--- | :--- | :--- |
| `--model DLinear_A` | — | 启用 3 号改进模型 |
| `--use_revin` | `1` | `1` 开启 / `0` 关闭 RevIN |
| `--use_multiscale` | `1` | `1` 开启多尺度分解 / `0` 回退官方单核 `moving_avg` |
| `--ms_kernels` | `'13,25,49'` | 逗号分隔的奇数滑动平均窗口尺寸列表 |
| `--use_freq_filter` | `1` | `1` 开启 / `0` 关闭季节项 `rFFT` 低通去噪 |
| `--freq_cutoff_ratio` | `0.5` | 低频保留比例，取值 `(0, 1]` |

> 说明：若小组首版范围决定只采用 `RevIN + 多尺度滑动平均`（暂不启用频域滤波），只需传入 `--use_freq_filter 0`，无需修改代码。

---

## 4. 真实自测记录（代码级验收，非真实数据集训练）

* **自测环境**：Python 3.10.11，`torch 2.11.0+cu128`，`numpy 1.26.4`，单卡 NVIDIA GeForce RTX 5060 (8GB)
* **执行命令**：`python test_task3_smoke.py`（随机张量 `B=16, L=336, T=96, C=21`，固定种子 `2021`）
* **实测结果**：
  * **基线精确还原验证**：`DLinear_A(0/0/0)` 加载官方 `DLinear` 权重后，前向输出最大绝对误差为 **`0.00e+00`**。
  * **开关组合、形状、梯度与参数量验证**（全部参数均通过非空且有限梯度检查）：

| 配置 | 可训练参数量 | 输出形状 | 状态 |
| :--- | ---: | :--- | :--- |
| 官方 `DLinear` | 64,704 | `(16, 96, 21)` | PASS |
| `DLinear_A` (`0/0/0`, 等价基线) | 64,704 | `(16, 96, 21)` | PASS |
| `DLinear_A` (`+RevIN`) | 64,746 | `(16, 96, 21)` | PASS |
| `DLinear_A` (`+RevIN +MultiScale`) | 64,749 | `(16, 96, 21)` | PASS |
| `DLinear_A` (`+RevIN +MultiScale +FreqFilt`) | 64,834 | `(16, 96, 21)` | PASS |
| `DLinear_A` (`full`, `--individual`) | 1,358,914 | `(16, 96, 21)` | PASS |

* **CLI 参数解析验证**：`python run_longExp.py --help` 正常识别全部 5 个新增参数。

---

## 5. 当前限制与待办

* 本次提交仅完成了**模型实现、接口注册、基线等价还原及随机张量 GPU 冒烟测试**，**尚未接入真实数据集（ETTh1/ETTh2/ETTm1/Weather）开展训练与指标验证**。
* 待 2 号交付统一数据集与冻结基线配置后，将在 `ETTh1` 与 `ETTm1` 上补充真实训练验证日志及超参调优记录。
