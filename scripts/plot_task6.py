"""Generate the six course-report figures from Task 5 tables and original ETTh2 observations."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "02_Experiments"
FIGURES = ROOT / "03_Results" / "figures"
DATASETS = ("ETTh1", "ETTh2", "ETTm1", "Weather")
HORIZONS = (96, 192, 336, 720)
LOOKBACK = 336
MODELS = ("Autoformer", "Linear", "NLinear", "DLinear", "RLinear", "MS_MixLinear")
LABELS = {"MS_MixLinear": "MS-MixLinear"}
COLORS = dict(zip(MODELS, ("#7551a5", "#8194a7", "#569787", "#2871ae", "#a2712c", "#ca4b38")))


def configure_style(font_path):
    if font_path:
        font_manager.fontManager.addfont(font_path)
        family = font_manager.FontProperties(fname=font_path).get_name()
    else:
        installed = {font.name for font in font_manager.fontManager.ttflist}
        family = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC")
                       if name in installed), None)
        if family is None:
            raise SystemExit("需要中文字体。请使用 --font 指定字体文件。")
    plt.rcParams.update({
        "font.family": family, "font.size": 10, "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.unicode_minus": False, "text.color": "#203049",
        "axes.labelcolor": "#203049", "axes.edgecolor": "#a5afbc",
        "xtick.color": "#38485e", "ytick.color": "#38485e",
        "grid.color": "#dce2e9", "grid.linewidth": 0.7,
        "legend.frameon": False, "savefig.facecolor": "white",
    })


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def panels(title, figsize=(10, 6)):
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(title, fontsize=15)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.85, bottom=0.14, hspace=0.42, wspace=0.28)
    return fig, axes.flat


def plot_ablation(sheet, out):
    arms = ("DLinear_A", "DLinear_B", "MS_MixLinear")
    names = ("+A", "+B", "+A+B")
    colors = ("#529689", "#a97935", COLORS["MS_MixLinear"])
    fig, axes = panels("三种子消融 · 相对 DLinear 的误差变化")
    for dataset, ax in zip(DATASETS, axes):
        data = sheet[sheet.dataset == dataset].set_index(["arm", "pred_len"])
        if not (data.n_seeds == 3).all():
            raise ValueError(f"{dataset} does not contain three seeds per configuration")
        baseline = data.loc["DLinear"].loc[list(HORIZONS), "mse_mean"]
        for i, (arm, name, color) in enumerate(zip(arms, names, colors)):
            mean = data.loc[arm].loc[list(HORIZONS), "mse_mean"]
            gain = 100 * (baseline - mean) / baseline
            ax.bar(np.arange(4) + (i - 1) * 0.23, gain, width=0.21, color=color, label=name, zorder=3)
        ax.axhline(0, color="#59677a", lw=0.8)
        ax.set(title=dataset, ylabel="MSE 降低（%）", xticks=np.arange(4), xticklabels=HORIZONS)
        ax.grid(axis="y")
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.047))
    fig.text(0.5, 0.025, "预测步长 · 以同配置 DLinear 的三种子均值为分母，正值为改善", ha="center", fontsize=9)
    save(fig, out, "01_ablation")


def plot_efficiency(main, efficiency, out):
    keys = ["model", "dataset", "seq_len", "pred_len"]
    joined = main.merge(efficiency, on=keys, validate="one_to_one")
    fig, axes = panels("预测精度与训练耗时 · 预测 96 步")
    for dataset, ax in zip(DATASETS, axes):
        rows = joined[(joined.dataset == dataset) & (joined.pred_len == 96)].set_index("model").loc[list(MODELS)]
        if not (rows.s_per_epoch_last > 0).all():
            raise ValueError(f"Missing positive steady-state timing for {dataset}")
        for model, row in rows.iterrows():
            ax.scatter(row.s_per_epoch_last, row.mse, color=COLORS[model],
                       s=49, linewidth=0.7, edgecolor="white", zorder=3)
        ax.set(title=dataset, xscale="log", ylabel="测试 MSE")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.grid(axis="both")
    legend = [Line2D([], [], marker="o", linestyle="none", color=COLORS[model],
                     label=LABELS.get(model, model)) for model in MODELS]
    fig.legend(handles=legend, loc="lower center", ncol=6, bbox_to_anchor=(0.5, 0.047))
    fig.text(0.5, 0.025, "最后一轮训练耗时（秒，对数轴）", ha="center", fontsize=9)
    save(fig, out, "02_accuracy_speed")


def plot_sensitivity(sheet, out):
    fig, axes = panels("回看窗口长度敏感性")
    for dataset, ax in zip(DATASETS, axes):
        for model in ("DLinear", "MS_MixLinear"):
            for horizon, line in ((96, "-"), (720, "--")):
                rows = sheet[(sheet.dataset == dataset) & (sheet.model == model)
                             & (sheet.pred_len == horizon)].sort_values("seq_len")
                if rows.seq_len.tolist() != [96, 192, 336, 512]:
                    raise ValueError(f"Unexpected sensitivity grid: {dataset}/{model}/{horizon}")
                ax.plot(rows.seq_len, rows.mse, line, color=COLORS[model], marker="o",
                        markersize=4.5, label=f"{LABELS.get(model, model)} · {horizon} 步")
        ax.set(title=dataset, ylabel="测试 MSE", xticks=(96, 192, 336, 512))
        ax.grid(axis="y")
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.047))
    fig.text(0.5, 0.025, "历史输入长度（步）", ha="center", fontsize=9)
    save(fig, out, "03_lookback")


def plot_main_comparison(main, out):
    rows = main[(main.seq_len == LOOKBACK) & (main.seed == 2021)]
    index = pd.MultiIndex.from_product((DATASETS, HORIZONS), names=("dataset", "pred_len"))
    table = rows.pivot(index=["dataset", "pred_len"], columns="model", values="mse").loc[index]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    fig.suptitle("主对比 · MS-MixLinear 相对线性基线", fontsize=15)
    comparisons = [
        100 * (table.DLinear - table.MS_MixLinear) / table.DLinear,
        100 * (table.RLinear - table.MS_MixLinear) / table.RLinear,
    ]
    limit = max(float(values.abs().max()) for values in comparisons)
    for ax, values, baseline in zip(axes, comparisons, ("DLinear", "RLinear")):
        grid = values.to_numpy().reshape(len(DATASETS), len(HORIZONS))
        heat = ax.imshow(grid, cmap="RdBu", norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
        ax.set(title=f"相对 {baseline}", xlabel="预测步长",
               xticks=range(len(HORIZONS)), xticklabels=HORIZONS,
               yticks=range(len(DATASETS)), yticklabels=DATASETS)
        for (row, col), value in np.ndenumerate(grid):
            ax.text(col, row, f"{value:+.2f}", va="center", ha="center",
                    color="white" if abs(value) > 0.65 * limit else "#203049")
    fig.colorbar(heat, ax=axes, shrink=0.85, label="相对 MSE 降低（%）")
    fig.supxlabel("同配置基线为分母 · 正值表示 MSE 降低 · 输入 336 步，种子 2021", fontsize=9)
    save(fig, out, "04_main_comparison")


def plot_observations(dataset_root, out):
    raw_path = dataset_root / "ETTh2.csv"
    observed_hash = sha256(raw_path)
    checksum_rows = (EXPERIMENTS / "baselines" / "SHA256SUMS").read_text(encoding="utf-8")
    checksums = {path: checksum for checksum, path in (line.split() for line in checksum_rows.splitlines())}
    if observed_hash != checksums["dataset/ETTh2.csv"]:
        raise ValueError("ETTh2.csv differs from the benchmark data recorded in SHA256SUMS")

    order = pd.read_csv(
        EXPERIMENTS / "sample_order" / "sample_order_ETTh2_sl336_pl96.csv",
        parse_dates=["target_start", "target_end"],
    )
    raw = pd.read_csv(raw_path, parse_dates=["date"]).set_index("date")
    test = raw.loc[order.target_start.min():order.target_end.max()]
    if not test.index.equals(pd.date_range(test.index[0], test.index[-1], freq="h")):
        raise ValueError("ETTh2 target span must contain consecutive hourly observations")
    change = test.HUFL.diff()
    absolute = change.abs().dropna()
    event = absolute.idxmax()
    before = event - pd.Timedelta(hours=1)
    start = event - pd.Timedelta(hours=24)
    end = event + pd.Timedelta(hours=24)
    context = test.loc[start:end]
    p99 = float(absolute.quantile(0.99))
    fig, (ax, hist) = plt.subplots(
        1, 2, figsize=(10.5, 4.35), width_ratios=(1.55, 1), layout="constrained")
    fig.suptitle("ETTh2 原始观测 · HUFL 小时变化", fontsize=15)
    ax.plot(context.index, context.HUFL, lw=1.65, color=COLORS["DLinear"])
    ax.scatter([before, event], test.loc[[before, event], "HUFL"], color=COLORS["MS_MixLinear"], zorder=3)
    ax.axvline(event, ls=":", lw=1, color=COLORS["MS_MixLinear"])
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=(6, 18)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    ax.tick_params(axis="x", labelrotation=15)
    ax.set(title="绝对小时变化最大处及前后观测", ylabel="HUFL（CSV 原始量纲）", xlabel="原始时间戳")
    ax.grid(axis="y")
    hist.hist(absolute, bins=28, color="#7da7c8", edgecolor="white")
    hist.axvline(p99, color="#93631e", ls="--", label=f"第 99 百分位 {p99:.2f}")
    hist.axvline(absolute.loc[event], color=COLORS["MS_MixLinear"], label=f"最大值 {absolute.loc[event]:.2f}")
    hist.set(title="测试目标覆盖区间的变化分布", xlabel="绝对小时变化（原始量纲）", ylabel="相邻小时配对数", yscale="log")
    hist.legend(fontsize=8)
    fig.supxlabel("数据来源：ETTh2.csv 和样本顺序表 · 图中为实际观测", fontsize=9)
    save(fig, out, "05_observed_change")
    return {
        "dataset": "ETTh2", "raw_csv_sha256": observed_hash, "variable": "HUFL",
        "test_start": str(test.index[0]), "test_end": str(test.index[-1]),
        "observations": len(test), "adjacent_pairs": len(absolute),
        "selection": "Maximum absolute one-hour change; first time in case of a tie",
        "event_start": str(before), "event_end": str(event),
        "value_before": float(test.loc[before, "HUFL"]),
        "value_after": float(test.loc[event, "HUFL"]),
        "signed_change": float(change.loc[event]),
        "absolute_change_p99": p99,
    }


def plot_frequency_loss(sheet, out):
    rows = sheet.set_index(["dataset", "pred_len"]).sort_index()
    fig, axes = panels("时频混合损失 · 相同配置开关配对")
    for dataset, ax in zip(DATASETS, axes):
        values = rows.loc[dataset].loc[list(HORIZONS)]
        mse = 100 * (values.mse_freq_off - values.mse_freq_on) / values.mse_freq_off
        mae = 100 * (values.mae_freq_off - values.mae_freq_on) / values.mae_freq_off
        x = np.arange(len(HORIZONS))
        ax.bar(x - 0.16, mse, width=0.29, label="MSE", color="#2871ae", zorder=3)
        ax.bar(x + 0.16, mae, width=0.29, label="MAE", color="#529689", zorder=3)
        ax.axhline(0, color="#59677a", lw=0.8)
        ax.set(title=dataset, ylabel="误差降低（%）", xticks=x, xticklabels=HORIZONS)
        ax.grid(axis="y")
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.047))
    fig.text(0.5, 0.025, "预测步长 · 关闭损失为分母，正值为改善 · 单种子配对", ha="center", fontsize=9)
    save(fig, out, "06_frequency_loss")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, default=EXPERIMENTS / "all_results.xlsx")
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "dataset")
    parser.add_argument("--out-dir", type=Path, default=FIGURES)
    parser.add_argument("--font", type=Path, help="Optional path to a font with Chinese glyphs")
    args = parser.parse_args()
    configure_style(args.font)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sheets = ["main", "multi_seed", "efficiency", "sensitivity", "freq_loss"]
    tables = pd.read_excel(args.workbook, sheet_name=sheets)
    plot_ablation(tables["multi_seed"], args.out_dir)
    plot_efficiency(tables["main"], tables["efficiency"], args.out_dir)
    plot_sensitivity(tables["sensitivity"], args.out_dir)
    plot_main_comparison(tables["main"], args.out_dir)
    case = plot_observations(args.dataset_root, args.out_dir)
    plot_frequency_loss(tables["freq_loss"], args.out_dir)
    record = {"workbook": args.workbook.name, "workbook_sha256": sha256(args.workbook),
              "workbook_sheets": sheets, "observed_case": case}
    (args.out_dir / "observation_case.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Wrote six figures and observation_case.json.")


if __name__ == "__main__":
    main()
