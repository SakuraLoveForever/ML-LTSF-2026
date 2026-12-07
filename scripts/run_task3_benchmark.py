"""
Reproducible benchmark script for Task-3:
Compares official DLinear vs. DLinear_A across ETTh1, ETTh2, ETTm1, ETTm2, and weather
under identical official hyperparameters (matching scripts/EXP-LongForecasting/Linear/*.sh)
and fixed random seed (2021).

Also runs sub-module ablations (+RevIN, +RevIN+MultiScale) on ETTh1, ETTh2, and weather
for pred_len in [96, 336] to isolate each component's contribution.

Outputs:
  - 03_Results/task3_dlinear_vs_dlinear_a_raw.csv
  - 03_Results/task3_dlinear_vs_dlinear_a.md
"""

import csv
import os
import random
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

# Ensure repo root is on sys.path when invoked from scripts/
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import exp.exp_main as exp_main_mod
from exp.exp_main import Exp_Main
from utils.metrics import metric

# Skip per-batch PDF plotting during benchmark sweeps (preserves 100% identical numerical results)
exp_main_mod.visual = lambda *args, **kwargs: None

SEED = 2021
SEQ_LEN = 336
PRED_LENS = [96, 192, 336, 720]

# Official hyperparameters directly matching scripts/EXP-LongForecasting/Linear/*.sh
DATASET_CONFIGS = [
    {"name": "ETTh1",   "data": "ETTh1",  "file": "ETTh1.csv",   "enc_in": 7,  "bs": 32, "lr_map": {96: 0.005, 192: 0.005, 336: 0.005, 720: 0.005}},
    {"name": "ETTh2",   "data": "ETTh2",  "file": "ETTh2.csv",   "enc_in": 7,  "bs": 32, "lr_map": {96: 0.05,  192: 0.05,  336: 0.05,  720: 0.05}},
    {"name": "ETTm1",   "data": "ETTm1",  "file": "ETTm1.csv",   "enc_in": 7,  "bs": 8,  "lr_map": {96: 0.0001, 192: 0.0001, 336: 0.0001, 720: 0.0001}},
    {"name": "ETTm2",   "data": "ETTm2",  "file": "ETTm2.csv",   "enc_in": 7,  "bs": 32, "lr_map": {96: 0.001, 192: 0.001, 336: 0.01,  720: 0.01}},
    {"name": "Weather", "data": "custom", "file": "weather.csv", "enc_in": 21, "bs": 16, "lr_map": {96: 0.0001, 192: 0.0001, 336: 0.0001, 720: 0.0001}},
]

MAIN_MODELS = [
    {"tag": "DLinear", "model": "DLinear", "use_revin": 0, "use_multiscale": 0, "use_freq_filter": 0},
    {"tag": "DLinear_A", "model": "DLinear_A", "use_revin": 1, "use_multiscale": 1, "use_freq_filter": 1},
]

ABLATION_DATASETS = {"ETTh1", "ETTh2", "Weather"}
ABLATION_PRED_LENS = {96, 336}
ABLATION_MODELS = [
    {"tag": "DLinear_A (+RevIN)", "model": "DLinear_A", "use_revin": 1, "use_multiscale": 0, "use_freq_filter": 0},
    {"tag": "DLinear_A (+RevIN+MS)", "model": "DLinear_A", "use_revin": 1, "use_multiscale": 1, "use_freq_filter": 0},
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def make_args(ds_cfg, pred_len: int, model_cfg: dict) -> SimpleNamespace:
    lr = ds_cfg["lr_map"][pred_len]
    return SimpleNamespace(
        is_training=1,
        train_only=False,
        model_id=f"{ds_cfg['name']}_{SEQ_LEN}_{pred_len}",
        model=model_cfg["model"],
        data=ds_cfg["data"],
        root_path="./dataset/",
        data_path=ds_cfg["file"],
        features="M",
        target="OT",
        freq="h",
        checkpoints="./checkpoints/",
        seq_len=SEQ_LEN,
        label_len=48,
        pred_len=pred_len,
        individual=False,
        use_revin=model_cfg["use_revin"],
        use_multiscale=model_cfg["use_multiscale"],
        ms_kernels="13,25,49",
        use_freq_filter=model_cfg["use_freq_filter"],
        freq_cutoff_ratio=0.5,
        embed_type=0,
        enc_in=ds_cfg["enc_in"],
        dec_in=ds_cfg["enc_in"],
        c_out=ds_cfg["enc_in"],
        d_model=512,
        n_heads=8,
        e_layers=2,
        d_layers=1,
        d_ff=2048,
        moving_avg=25,
        factor=1,
        distil=True,
        dropout=0.05,
        embed="timeF",
        activation="gelu",
        output_attention=False,
        do_predict=False,
        num_workers=0,
        itr=1,
        train_epochs=10,
        batch_size=ds_cfg["bs"],
        patience=3,
        learning_rate=lr,
        des=model_cfg["tag"].replace(" ", "_").replace("(", "").replace(")", "").replace("+", "p"),
        loss="mse",
        lradj="type1",
        use_amp=False,
        use_gpu=torch.cuda.is_available(),
        gpu=0,
        use_multi_gpu=False,
        devices="0",
        test_flop=False,
    )


def evaluate_model_mse_mae(exp: Exp_Main) -> tuple[float, float]:
    """Run exact test pass matching Exp_Main.test() and return (mse, mae)."""
    _, test_loader = exp._get_data(flag="test")
    preds, trues = [], []
    exp.model.eval()
    with torch.no_grad():
        for batch_x, batch_y, _, _ in test_loader:
            batch_x = batch_x.float().to(exp.device)
            batch_y = batch_y.float().to(exp.device)
            outputs = exp.model(batch_x)
            f_dim = -1 if exp.args.features == "MS" else 0
            outputs = outputs[:, -exp.args.pred_len:, f_dim:].detach().cpu().numpy()
            batch_y = batch_y[:, -exp.args.pred_len:, f_dim:].detach().cpu().numpy()
            preds.append(outputs)
            trues.append(batch_y)
    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    mae, mse, *_ = metric(preds, trues)
    return float(mse), float(mae)


def run_single(ds_cfg: dict, pred_len: int, model_cfg: dict, commit_hash: str) -> dict:
    set_seed(SEED)
    args = make_args(ds_cfg, pred_len, model_cfg)
    setting = f"bench_{ds_cfg['name']}_{model_cfg['tag'].replace(' ', '_')}_sl{SEQ_LEN}_pl{pred_len}_s{SEED}"
    setting = setting.replace("(", "").replace(")", "").replace("+", "p")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    exp = Exp_Main(args)
    params = sum(p.numel() for p in exp.model.parameters() if p.requires_grad)

    t0 = time.perf_counter()
    exp.train(setting)
    train_sec = time.perf_counter() - t0

    mse, mae = evaluate_model_mse_mae(exp)
    peak_mem_mb = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if torch.cuda.is_available()
        else 0.0
    )

    # Clean up per-run checkpoint to save disk space
    ckpt_path = os.path.join(args.checkpoints, setting, "checkpoint.pth")
    if os.path.exists(ckpt_path):
        try:
            os.remove(ckpt_path)
            os.rmdir(os.path.dirname(ckpt_path))
        except OSError:
            pass

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    row = {
        "commit": commit_hash,
        "dataset": ds_cfg["name"],
        "seq_len": SEQ_LEN,
        "pred_len": pred_len,
        "model_tag": model_cfg["tag"],
        "model": model_cfg["model"],
        "use_revin": model_cfg["use_revin"],
        "use_multiscale": model_cfg["use_multiscale"],
        "use_freq_filter": model_cfg["use_freq_filter"],
        "seed": SEED,
        "individual": False,
        "batch_size": args.batch_size,
        "lr": args.learning_rate,
        "mse": round(mse, 6),
        "mae": round(mae, 6),
        "params": params,
        "train_sec": round(train_sec, 2),
        "peak_mem_mb": round(peak_mem_mb, 1),
    }
    print(
        f"[DONE] {row['dataset']:7s} | pl={pred_len:3d} | {row['model_tag']:22s} | "
        f"MSE={row['mse']:.4f} | MAE={row['mae']:.4f} | params={params:,} | {train_sec:.1f}s | VRAM={peak_mem_mb:.1f}MB",
        flush=True,
    )
    return row


def write_markdown_report(rows: list[dict], md_path: str, commit_hash: str, gpu_name: str):
    lookup = {(r["dataset"], r["pred_len"], r["model_tag"]): r for r in rows}
    datasets = [d["name"] for d in DATASET_CONFIGS]

    lines = [
        "# 3 号实测对比结果：原始 `DLinear` vs 改进 `DLinear_A`",
        "",
        f"- **代码提交**：`{commit_hash}`（分支 `feat/improve-a`）",
        f"- **运行硬件**：`{gpu_name}`，Python `{sys.version.split()[0]}`，PyTorch `{torch.__version__}`",
        f"- **统一设置**：`seq_len={SEQ_LEN}`，`features=M`，`individual=False`，`seed={SEED}`，`train_epochs=10`，`patience=3`，其余超参严格沿用官方 `scripts/EXP-LongForecasting/Linear/*.sh`。",
        "- **相对变化定义**（遵循 `02_Experiments/protocol.md`）：`ΔMSE (%) = (DLinear MSE - DLinear_A MSE) / DLinear MSE × 100%`（**正值表示误差降低/改进有效，负值表示退化**）。",
        "",
        "## 一、主对比总表（5 个数据集 × 4 个预测步长）",
        "",
        "| 数据集 | 预测步长 | 原始 `DLinear` MSE | 原始 `DLinear` MAE | 改进 `DLinear_A` MSE | 改进 `DLinear_A` MAE | ΔMSE (%) | ΔMAE (%) | 参数量 (Base / Ours) | 训练总耗时 (Base / Ours) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]

    win_mse_cnt, total_cnt = 0, 0
    ds_avg_rows = []
    for ds in datasets:
        base_mses, ours_mses, base_maes, ours_maes = [], [], [], []
        for pl in PRED_LENS:
            b = lookup[(ds, pl, "DLinear")]
            o = lookup[(ds, pl, "DLinear_A")]
            d_mse = (b["mse"] - o["mse"]) / b["mse"] * 100.0
            d_mae = (b["mae"] - o["mae"]) / b["mae"] * 100.0
            total_cnt += 1
            if o["mse"] < b["mse"]:
                win_mse_cnt += 1
            base_mses.append(b["mse"])
            ours_mses.append(o["mse"])
            base_maes.append(b["mae"])
            ours_maes.append(o["mae"])
            b_mse_s = f"**{b['mse']:.4f}**" if b["mse"] < o["mse"] else f"{b['mse']:.4f}"
            o_mse_s = f"**{o['mse']:.4f}**" if o["mse"] < b["mse"] else f"{o['mse']:.4f}"
            b_mae_s = f"**{b['mae']:.4f}**" if b["mae"] < o["mae"] else f"{b['mae']:.4f}"
            o_mae_s = f"**{o['mae']:.4f}**" if o["mae"] < b["mae"] else f"{o['mae']:.4f}"
            lines.append(
                f"| {ds} | {pl} | {b_mse_s} | {b_mae_s} | {o_mse_s} | {o_mae_s} | "
                f"{d_mse:+.2f}% | {d_mae:+.2f}% | {b['params']:,} / {o['params']:,} | "
                f"{b['train_sec']:.1f}s / {o['train_sec']:.1f}s |"
            )
        bm, om = float(np.mean(base_mses)), float(np.mean(ours_mses))
        bma, oma = float(np.mean(base_maes)), float(np.mean(ours_maes))
        ds_avg_rows.append((ds, bm, bma, om, oma, (bm - om) / bm * 100.0, (bma - oma) / bma * 100.0))

    lines.extend([
        "",
        f"> **主表胜率统计（单种子 `seed={SEED}`）**：在 20 个 `(数据集, 步长)` 组合中，`DLinear_A` 在 **{win_mse_cnt} / {total_cnt}** 组上取得更低的 MSE。",
        "",
        "## 二、各数据集四步长均值汇总（注：单数据集内部均在同一标准化尺度下求均值）",
        "",
        "| 数据集 | `DLinear` Avg MSE | `DLinear` Avg MAE | `DLinear_A` Avg MSE | `DLinear_A` Avg MAE | Avg ΔMSE (%) | Avg ΔMAE (%) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for ds, bm, bma, om, oma, dm, dma in ds_avg_rows:
        lines.append(f"| {ds} | {bm:.4f} | {bma:.4f} | {om:.4f} | {oma:.4f} | {dm:+.2f}% | {dma:+.2f}% |")

    lines.extend([
        "",
        "## 三、3 号子模块拆解消融表（`ETTh1` / `ETTh2` / `Weather`，`pred_len ∈ {96, 336}`）",
        "",
        "| 数据集 | 预测步长 | `DLinear` (0/0/0) | `+RevIN` (1/0/0) | `+RevIN+MS` (1/1/0) | `DLinear_A Full` (1/1/1) |",
        "| :--- | ---: | :---: | :---: | :---: | :---: |",
    ])
    for ds in ["ETTh1", "ETTh2", "Weather"]:
        for pl in [96, 336]:
            r0 = lookup[(ds, pl, "DLinear")]
            r1 = lookup[(ds, pl, "DLinear_A (+RevIN)")]
            r2 = lookup[(ds, pl, "DLinear_A (+RevIN+MS)")]
            r3 = lookup[(ds, pl, "DLinear_A")]
            vals = [r0, r1, r2, r3]
            best_mse = min(v["mse"] for v in vals)
            cells = []
            for v in vals:
                txt = f"{v['mse']:.4f} / {v['mae']:.4f}"
                cells.append(f"**{txt}**" if v["mse"] == best_mse else txt)
            lines.append(f"| {ds} | {pl} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")

    lines.extend([
        "",
        "*(单元格格式为 `MSE / MAE`，同行最低 MSE 加粗；完整字段及原始超参记录见 `03_Results/task3_dlinear_vs_dlinear_a_raw.csv`。)*",
        "",
    ])

    with open(md_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))


def main():
    os.chdir(REPO_ROOT)
    os.makedirs(os.path.join(REPO_ROOT, "03_Results"), exist_ok=True)
    commit_hash = get_git_commit()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== Starting Task-3 Benchmark on {gpu_name} (commit={commit_hash}) ===", flush=True)

    rows = []
    # 1. Main comparison: 5 datasets x 4 horizons x 2 models = 40 runs
    for ds_cfg in DATASET_CONFIGS:
        for pl in PRED_LENS:
            for m_cfg in MAIN_MODELS:
                rows.append(run_single(ds_cfg, pl, m_cfg, commit_hash))

    # 2. Sub-module ablation: 3 datasets x 2 horizons x 2 intermediate variants = 12 runs
    for ds_cfg in DATASET_CONFIGS:
        if ds_cfg["name"] not in ABLATION_DATASETS:
            continue
        for pl in PRED_LENS:
            if pl not in ABLATION_PRED_LENS:
                continue
            for m_cfg in ABLATION_MODELS:
                rows.append(run_single(ds_cfg, pl, m_cfg, commit_hash))

    csv_path = os.path.join(REPO_ROOT, "03_Results", "task3_dlinear_vs_dlinear_a_raw.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = os.path.join(REPO_ROOT, "03_Results", "task3_dlinear_vs_dlinear_a.md")
    write_markdown_report(rows, md_path, commit_hash, gpu_name)
    print(f"\n=== ALL {len(rows)} RUNS COMPLETE ===")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved MD : {md_path}")


if __name__ == "__main__":
    main()
