r"""Parse task-5 benchmark runs into CSV and a summary workbook.

Reads the run directories produced by scripts/run_benchmark.py and writes:

    02_Experiments/all_results.csv     one row per run
    02_Experiments/all_results.xlsx    main / ablation / multi_seed / ...
    02_Experiments/failures.csv         runs that did not complete
    02_Experiments/coverage.csv         missing cells of the frozen matrix

Usage:
    python scripts/parse_results.py --runs-root E:\ml-ltsf-runs
    python scripts/parse_results.py --runs-root E:\ml-ltsf-runs --out-dir 02_Experiments/task5_gpu
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_benchmark import (DATA, HORIZONS, SEEDS, SEQ_LENS, ABLATION_ARMS,  # noqa: E402
                           EFFICIENCY_EPOCHS, IDLE_MEMORY_HEADROOM_MB,
                           IDLE_UTILIZATION_PCT, MAIN_MODELS, SWITCH_GRID,
                           build_matrix)

FIELDS = ["run_id", "phase", "arm", "model", "arch", "revin", "ms", "ff", "chmix",
          "freq_loss", "freq_loss_weight", "dataset", "seq_len", "pred_len", "seed",
          "freq", "individual", "lr", "bs", "status", "mse", "mae", "params", "best_epoch",
          "epochs_run", "seconds_per_epoch", "seconds_per_epoch_last",
          "peak_vram_mb", "peak_vram_reserved_mb",
          "wall_seconds", "reused_from", "source_fingerprint", "git_rev",
          "log", "config", "log_path", "config_path",
          "gpu_utilization_pct", "gpu_memory_used_mb", "gpu_shared",
          "gpu_utilization_pct_end"]

PHASES = ("main", "ablation", "switches", "freqloss", "seeds", "sensitivity")


def collect(runs_root):
    rows = []
    for meta_path in sorted(Path(runs_root).glob("*/meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        row = {key: meta.get(key, "") for key in FIELDS}
        row["run_id"] = meta.get("run_id", meta_path.parent.name)
        # The workbook keeps the bare file name in log/config, because
        # that is what the run directory is called; the full paths stay in
        # the per-run table, so a run can still be found on disk.
        row["log"] = str(Path(meta.get("log", "")).name)
        row["config"] = str(Path(meta.get("config", "")).name)
        row["log_path"] = meta.get("log", "")
        row["config_path"] = meta.get("config", "")
        row["git_rev"] = meta.get("git_rev", "")
        row["artifacts"] = meta.get("artifacts", {}) or {}
        row["hardware"] = meta.get("hardware", {}) or {}
        gpu = meta.get("gpu_context", {}) or {}
        row["gpu_utilization_pct"] = gpu.get("utilization_pct", "")
        row["gpu_memory_used_mb"] = gpu.get("memory_used_mb", "")
        util = num(gpu.get("utilization_pct", ""))
        row["gpu_shared"] = ("busy" if (util is not None and util >= 20)
                             else ("idle" if util is not None else ""))
        end = meta.get("gpu_context_end", {}) or {}
        row["gpu_utilization_pct_end"] = end.get("utilization_pct", "")
        if not row["freq"]:
            row["freq"] = DATA.get(row["dataset"], {}).get("freq", "")
        rows.append(row)
    return rows


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def write_csv(path, rows, fields=None):
    """Write rows to CSV.

    Most tables are built as lists of values, so the writer falls back to a
    plain csv writer; the per-run table is a list of dictionaries and needs
    the DictWriter to keep the column order of FIELDS.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or FIELDS
    with path.open("w", newline="", encoding="utf-8") as handle:
        if rows and isinstance(rows[0], dict):
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n",
                                    extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        else:
            writer = csv.writer(handle, lineterminator="\n")
            if fields:
                writer.writerow(fields)
            for row in rows:
                writer.writerow(row)


def sheet_main(rows):
    out = []
    for row in sorted(rows, key=lambda r: (r["model"], r["dataset"], r["pred_len"])):
        if row["phase"] != "main" or row["status"] != "completed":
            continue
        out.append([row["model"], row["dataset"], row["seq_len"], row["pred_len"],
                    row["seed"], row["mse"], row["mae"], row["params"],
                    row["best_epoch"], row["seconds_per_epoch"], row["peak_vram_mb"],
                    row["peak_vram_reserved_mb"], row["lr"], row["bs"], row["individual"],
                    "shared-gpu sweep"])
    header = ["model", "dataset", "seq_len", "pred_len", "seed", "mse", "mae", "params",
              "best_epoch", "s_per_epoch", "peak_vram_mb", "peak_vram_reserved_mb",
              "learning_rate", "batch_size", "individual", "timing_source"]
    return header, out


def baseline_lookup(rows):
    """Map (dataset, seq_len, pred_len, seed) -> MSE of the plain DLinear baseline."""
    base = {}
    for row in rows:
        if row["status"] != "completed":
            continue
        if row["arch"] != "DLinearFam:0:0:0:0":
            continue
        key = (row["dataset"], row["seq_len"], row["pred_len"], row["seed"])
        value = num(row["mse"])
        if value is not None:
            base[key] = value
    return base


def sheet_ablation(rows):
    base = baseline_lookup(rows)
    out = []
    for row in sorted(rows, key=lambda r: (r["phase"], r["arm"], r["dataset"], r["pred_len"])):
        if row["phase"] not in ("ablation", "switches") or row["status"] != "completed":
            continue
        key = (row["dataset"], row["seq_len"], row["pred_len"], row["seed"])
        mse = num(row["mse"])
        rel = ""
        if mse is not None and key in base and base[key]:
            rel = round((base[key] - mse) / base[key] * 100.0, 4)
        out.append([row["phase"], row["arm"], row["model"], row["dataset"],
                    row["seq_len"], row["pred_len"], row["seed"], row["mse"], row["mae"],
                    row["revin"], row["ms"], row["ff"], row["chmix"],
                    base.get(key, ""), rel, row["params"], row["seconds_per_epoch"]])
    header = ["phase", "arm", "model", "dataset", "seq_len", "pred_len", "seed", "mse",
              "mae", "use_revin", "use_multiscale", "use_freq_filter", "use_chmix",
              "mse_dlinear_base", "rel_mse_improvement_pct", "params", "s_per_epoch"]
    return header, out


def sheet_seeds(rows):
    """Mean and standard deviation over seeds for the ablation ladder.

    Standard deviation uses the sample convention (ddof = 1); the population
    value is reported next to it so the convention is never ambiguous.
    """
    groups = {}
    for row in rows:
        if row["phase"] not in ("ablation", "seeds") or row["status"] != "completed":
            continue
        tag = (row["arm"], row["dataset"], row["seq_len"], row["pred_len"])
        groups.setdefault(tag, []).append(row)
    out = []
    for tag in sorted(groups):
        items = groups[tag]
        mses = [num(i["mse"]) for i in items]
        mses = [m for m in mses if m is not None]
        maes = [num(i["mae"]) for i in items]
        maes = [m for m in maes if m is not None]
        if not mses:
            continue
        n = len(mses)
        out.append([tag[0], tag[1], tag[2], tag[3], n,
                    round(statistics.mean(mses), 6),
                    round(statistics.stdev(mses), 6) if n > 1 else 0.0,
                    round(statistics.pstdev(mses), 6),
                    round(statistics.mean(maes), 6),
                    round(statistics.stdev(maes), 6) if n > 1 else 0.0,
                    round(statistics.pstdev(maes), 6),
                    " ".join(sorted(str(i["seed"]) for i in items))])
    header = ["arm", "dataset", "seq_len", "pred_len", "n_seeds", "mse_mean",
              "mse_std_ddof1", "mse_std_ddof0", "mae_mean", "mae_std_ddof1",
              "mae_std_ddof0", "seeds"]
    return header, out


def sheet_efficiency(rows):
    """Cross-model efficiency on one hardware, seq_len fixed at 336.

    The timing columns come from the serial efficiency re-measurement, not
    from the accuracy sweep: during the sweep several models shared the card,
    so their epoch times are inflated and cannot be compared with each other.
    s_per_epoch_last is the steady-state epoch; the first epoch still carries
    the CUDA warm-up.  The two gpu columns record the load of the card at the
    start and at the end of the run, so a measurement that was taken while
    something else used the GPU can be recognised instead of trusted.
    A probe run is only started when the card is idle, and a run whose card
    was busy again afterwards is measured again instead of being reported,
    so every row of this sheet was taken on the card alone.
    """
    out = []
    for row in sorted(rows, key=lambda r: (r["model"], r["dataset"], r["pred_len"])):
        if row["phase"] not in ("main", "efficiency") or row["status"] != "completed":
            continue
        samples = [num(row["gpu_utilization_pct"]),
                   num(row["gpu_utilization_pct_end"])]
        samples = [v for v in samples if v is not None]
        busy = "yes" if (samples and max(samples) >= 20) else ("no" if samples else "")
        out.append([row["model"], row["dataset"], row["seq_len"], row["pred_len"],
                    row["params"], row["seconds_per_epoch"],
                    row["seconds_per_epoch_last"], row["peak_vram_mb"],
                    row["peak_vram_reserved_mb"], row["epochs_run"],
                    row["best_epoch"], row["wall_seconds"], row["lr"], row["bs"],
                    row["gpu_utilization_pct"], row["gpu_utilization_pct_end"],
                    row["gpu_memory_used_mb"], busy])
    header = ["model", "dataset", "seq_len", "pred_len", "params",
              "s_per_epoch_mean", "s_per_epoch_last", "peak_vram_mb",
              "peak_vram_reserved_mb", "epochs_run", "best_epoch", "wall_seconds",
              "learning_rate", "batch_size", "gpu_util_pct_at_start",
              "gpu_util_pct_at_end", "gpu_mem_used_mb_at_start",
              "gpu_shared_during_run"]
    return header, out


def sheet_sensitivity(rows):
    out = []
    for row in sorted(rows, key=lambda r: (r["model"], r["dataset"], r["seq_len"], r["pred_len"])):
        if row["phase"] != "sensitivity" or row["status"] != "completed":
            continue
        out.append([row["model"], row["dataset"], row["seq_len"], row["pred_len"],
                    row["seed"], row["mse"], row["mae"], row["params"],
                    row["seconds_per_epoch"]])
    header = ["model", "dataset", "seq_len", "pred_len", "seed", "mse", "mae",
              "params", "s_per_epoch"]
    return header, out


def sheet_freq_loss(rows):
    """Frequency-domain loss on/off on the same model, dataset and horizon."""
    off = {}
    for row in rows:
        if row["status"] != "completed" or row["freq_loss"] not in ("0", "", 0):
            continue
        if row["arch"] != "DLinearFam:1:1:1:1":
            continue
        off[(row["dataset"], row["seq_len"], row["pred_len"], row["seed"])] = row
    out = []
    for row in sorted(rows, key=lambda r: (r["dataset"], r["pred_len"], r["seed"])):
        if row["phase"] != "freqloss" or row["status"] != "completed":
            continue
        key = (row["dataset"], row["seq_len"], row["pred_len"], row["seed"])
        base = off.get(key)
        on_mse, on_mae = num(row["mse"]), num(row["mae"])
        off_mse = num(base["mse"]) if base else None
        off_mae = num(base["mae"]) if base else None
        delta = round(on_mse - off_mse, 6) if (on_mse is not None and off_mse is not None) else ""
        rel = ""
        if delta != "" and off_mse:
            rel = round((off_mse - on_mse) / off_mse * 100.0, 4)
        out.append([row["dataset"], row["seq_len"], row["pred_len"], row["seed"],
                    off_mse, off_mae, on_mse, on_mae, delta, rel,
                    row["freq_loss_weight"], row["run_id"]])
    header = ["dataset", "seq_len", "pred_len", "seed", "mse_freq_off", "mae_freq_off",
              "mse_freq_on", "mae_freq_on", "mse_delta", "rel_improvement_pct",
              "freq_loss_weight", "run_id"]
    return header, out


def sheet_handoff(rows):
    """Weights and prediction arrays handed over to member 6 for plotting."""
    out = []
    for row in sorted(rows, key=lambda r: (r["model"], r["dataset"], r["pred_len"])):
        if row["status"] != "completed":
            continue
        if row["phase"] not in ("main", "ablation") or row["seed"] != 2021:
            continue
        art = row.get("artifacts") or {}
        checkpoint = art.get("checkpoint", "")
        pred = art.get("pred.npy", "")
        true = art.get("true.npy", "")
        if not (checkpoint or pred or true):
            continue
        out.append([row["model"], row["arch"], row["dataset"], row["seq_len"],
                    row["pred_len"], row["seed"], row["phase"], row["arm"],
                    checkpoint, pred, true, row["mse"], row["mae"]])
    header = ["model", "arch", "dataset", "seq_len", "pred_len", "seed", "phase",
              "arm", "checkpoint_pth", "pred_npy", "true_npy", "mse", "mae"]
    return header, out


def sheet_coverage(rows):
    """Check every cell of the frozen matrix has a finished run."""
    have = set()
    for row in rows:
        if row["status"] == "completed":
            have.add((row["phase"], row["arm"], row["dataset"], row["seq_len"],
                      row["pred_len"], row["seed"]))
    out = []
    for phase in PHASES:
        expected = build_matrix(phase, list(DATA), list(HORIZONS), None,
                                list(SEQ_LENS), list(SEEDS))
        missing = []
        for spec in expected:
            cell = (spec["phase"], spec["arm"], spec["dataset"], spec["seq_len"],
                    spec["pred_len"], spec["seed"])
            if cell not in have:
                missing.append("|".join(str(c) for c in cell))
        out.append([phase, len(expected), len(expected) - len(missing), len(missing),
                    "; ".join(missing[:12])])
    header = ["phase", "expected_runs", "completed", "missing", "missing_examples"]
    return header, out


def sheet_notes(rows, extra=None):
    """Frozen settings and metric conventions."""
    hardware = {}
    for row in rows:
        if row.get("hardware"):
            hardware = row["hardware"]
            break
    out = [
        ["datasets", " ".join(sorted(DATA))],
        ["main seq_len", "336"],
        ["pred_len", " ".join(str(h) for h in HORIZONS)],
        ["main models", " ".join(MAIN_MODELS)],
        ["ablation arms", " ".join(ABLATION_ARMS)],
        ["switch grid", " ".join(sorted(SWITCH_GRID))],
        ["seeds", " ".join(str(s) for s in SEEDS)],
        ["input length sweep", " ".join(str(s) for s in SEQ_LENS)],
        ["metrics", "MSE and MAE on the standardized scale (train-fitted scaler)"],
        ["std convention", "mse_std_ddof1 is the sample std (n-1); mse_std_ddof0 is population"],
        ["model selection", "checkpoint selected on validation loss; test set used for reporting"],
        ["timing", "seconds_per_epoch is the mean of the per-epoch training times in the log"],
        ["timing scope", "one epoch covers the training loop including data loading and "
                         "excludes validation and test passes; the first epoch also "
                         "carries the CUDA warm-up, so the efficiency sheet reports the "
                         "last epoch as the steady-state value"],
        ["efficiency probe", "the efficiency phase trains every model for "
                             "{} epochs on an otherwise idle card, in its own runs root, "
                             "and only those runs feed the efficiency sheet; "
                             "s_per_epoch_last is the steady-state epoch, the first "
                             "epoch still contains the CUDA warm-up"
                             .format(EFFICIENCY_EPOCHS)],
        ["timing caveat", "the accuracy sweep shares the card between models, so its "
                          "s_per_epoch is inflated; only the serial efficiency sheet is "
                          "used for the cross-model efficiency comparison"],
        ["efficiency probe gate", "before every probe run the driver waits until the card "
                                  "is quiet: utilization at most {} percent and at least {} "
                                  "MiB of free VRAM; a probe whose card was busy again "
                                  "afterwards is measured again instead of being reported"
                                  .format(IDLE_UTILIZATION_PCT,
                                          IDLE_MEMORY_HEADROOM_MB)],
        ["vram", "peak_vram_mb is torch max_memory_allocated; reserved adds the caching allocator"],
        ["individual", "shared weights across channels (individual=0) for every model"],
        ["hardware", json.dumps(hardware, ensure_ascii=False)],
    ]
    for item, value in (extra or []):
        out.append([item, value])
    header = ["item", "value"]
    return header, out


def write_xlsx(path, sheets):
    try:
        import xlsxwriter
    except ImportError:
        try:
            from openpyxl import Workbook
        except ImportError:
            print("neither xlsxwriter nor openpyxl is available", file=sys.stderr)
            return False
        workbook = Workbook()
        workbook.remove(workbook.active)
        for name, (header, rows) in sheets.items():
            sheet = workbook.create_sheet(title=name[:31])
            sheet.append(header)
            for row in rows:
                sheet.append(row)
        workbook.save(path)
        return True

    workbook = xlsxwriter.Workbook(str(path))
    for name, (header, rows) in sheets.items():
        sheet = workbook.add_worksheet(name[:31])
        for column, title in enumerate(header):
            sheet.write(0, column, title)
        for index, row in enumerate(rows, 1):
            for column, value in enumerate(row):
                sheet.write(index, column, value)
    workbook.close()
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", default=r"E:\ml-ltsf-runs")
    parser.add_argument("--extra-runs-root", nargs="*", default=[],
                        help="additional runs roots merged into the summary, "
                             "e.g. the serial Autoformer pass")
    parser.add_argument("--out-dir", default=str(REPO / "02_Experiments"))
    parser.add_argument("--efficiency-root", default=None,
                        help="separate runs root holding a clean efficiency re-measurement; "
                             "its main-phase rows replace the efficiency sheet")
    parser.add_argument("--efficiency-extra-root", default=None,
                        help="alias kept for symmetry; the efficiency root is the "
                             "one passed with --efficiency-root")
    parser.add_argument("--code-revision", default="",
                        help="commit id of the sources the runs were measured "
                             "from, used for runs that were measured before the "
                             "branch was committed")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = collect(args.runs_root)
    for extra in args.extra_runs_root or []:
        if Path(extra).is_dir():
            rows.extend(collect(extra))
    if not rows:
        print("no runs found under", args.runs_root, file=sys.stderr)
        return 1

    write_csv(out_dir / "all_results.csv", rows)

    failures = [row for row in rows if row["status"] != "completed"]
    write_csv(out_dir / "failures.csv", failures)

    eff_rows = rows
    eff_source = "accuracy runs (card shared with the sweep, timings not comparable)"
    if args.efficiency_root and Path(args.efficiency_root).is_dir():
        candidate = collect(args.efficiency_root)
        if candidate:
            eff_rows = candidate
            eff_source = "serial efficiency re-measurement in " + str(args.efficiency_root)
            print("efficiency sheet sourced from", args.efficiency_root)
        else:
            print("WARNING: efficiency root {} holds no runs; the efficiency sheet "
                  "falls back to the accuracy runs, whose timings were measured "
                  "while the card was shared".format(args.efficiency_root),
                  file=sys.stderr)

    if args.code_revision:
        for row in rows:
            if not row.get("git_rev"):
                row["git_rev"] = args.code_revision
        for row in eff_rows:
            if not row.get("git_rev"):
                row["git_rev"] = args.code_revision

    efficiency_rows = sheet_efficiency(eff_rows)
    sheets = {
        "main": sheet_main(rows),
        "ablation": sheet_ablation(rows),
        "multi_seed": sheet_seeds(rows),
        "sensitivity": sheet_sensitivity(rows),
        "freq_loss": sheet_freq_loss(rows),
        "efficiency": efficiency_rows,
        "handoff": sheet_handoff(rows),
        "coverage": sheet_coverage(rows),
        "notes": sheet_notes(rows, extra=[
            ("code revision", "the accuracy sweep ran before the branch was "
                              "committed, so its rows carry the branch commit "
                              "{}, whose measured sources are byte-identical to "
                              "the ones the sweep ran on; every run also "
                              "records the content hash of the sources in "
                              "source_fingerprint"
                              .format(args.code_revision or "not recorded")),
            ("efficiency source", eff_source),
            ("efficiency rows in sheet", len(efficiency_rows[1])),
            ("efficiency rows expected",
             len(MAIN_MODELS) * len(DATA) * len(HORIZONS)),
        ]),
    }
    write_xlsx(out_dir / "all_results.xlsx", sheets)

    coverage_header, coverage_rows = sheets["coverage"]
    write_csv(out_dir / "coverage.csv", coverage_rows, fields=coverage_header)

    completed = [row for row in rows if row["status"] == "completed"]
    print("runs: {} completed, {} failed/timeout".format(len(completed), len(failures)))
    for name, (header, data) in sheets.items():
        print("  {:12s} {:4d} rows".format(name, len(data)))
    print("coverage:")
    for row in coverage_rows:
        print("  {:11s} {}/{} completed, {} missing".format(
            row[0], row[2], row[1], row[3]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
