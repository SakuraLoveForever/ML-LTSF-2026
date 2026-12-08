"""Run the course baseline grid with the upstream training entry point."""
import argparse
import csv
import itertools
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys

DATA = {
    "ETTh1": ("ETTh1.csv", "ETTh1", "h", 7, 32, .005),
    "ETTh2": ("ETTh2.csv", "ETTh2", "h", 7, 32, .05),
    "ETTm1": ("ETTm1.csv", "ETTm1", "t", 7, 8, .0001),
    "Weather": ("weather.csv", "custom", "t", 21, 16, .0001),
}
MODELS = ("DLinear", "NLinear", "Linear", "Autoformer")
HORIZONS = (96, 192, 336, 720)


def read_log(file):
    if not file.exists():
        return ("pending", "", "", "", "", "")
    text = file.read_text(errors="replace")
    result = re.search(r"^mse:([^,]+), mae:(\S+)", text, re.M)
    if result is None:
        return ("incomplete", "", "", "", "", "")
    params = re.search(r"^params:(\d+)", text, re.M)
    epochs = re.findall(r"^Epoch: \d+ cost time: ([\d.]+)", text, re.M)
    return ("completed", *result.groups(), params[1] if params else "",
            len(epochs), statistics.mean(map(float, epochs)) if epochs else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--datasets", nargs="+", choices=DATA, default=list(DATA))
    parser.add_argument("--horizons", nargs="+", choices=HORIZONS, type=int, default=HORIZONS)
    parser.add_argument("--logs", default="baseline_logs")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    logs = Path(args.logs)
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MPLBACKEND="Agg")
    env.setdefault("OMP_NUM_THREADS", "4")
    grid = list(itertools.product(args.models, args.datasets, args.horizons))
    for model, dataset, horizon in grid if not args.summarize else []:
        log = logs / f"{model}_{dataset}_336_{horizon}.log"
        if read_log(log)[0] == "completed":
            continue
        filename, loader, freq, channels, batch, lr = DATA[dataset]
        if not (Path("dataset") / filename).is_file():
            print(f"Missing dataset/{filename}", flush=True)
            continue
        if model == "Autoformer":
            batch, lr = 32, .0001
        cmd = [sys.executable, "-u", "run_longExp.py", "--is_training", "1",
               "--root_path", "./dataset/", "--data_path", filename,
               "--model_id", f"{dataset}_336_{horizon}", "--data", loader,
               "--model", model, "--features", "M", "--freq", freq,
               "--seq_len", "336", "--pred_len", str(horizon), "--itr", "1",
               "--num_workers", "0", "--batch_size", str(batch),
               "--learning_rate", str(lr)]
        for flag in ("--enc_in", "--dec_in", "--c_out"):
            cmd += [flag, str(channels)]
        print(f"Running {log}", flush=True)
        with log.open("w") as output:
            completed = subprocess.run(cmd, stdout=output, stderr=subprocess.STDOUT, env=env)
        if completed.returncode:
            print(f"Exit {completed.returncode}: {log}", flush=True)

    with Path("paper_table2.csv").open(newline="") as source:
        references = {(r["model"], r["dataset"], int(r["pred_len"])): r
                      for r in csv.DictReader(source)}
    with (logs / "results.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["model", "dataset", "seq_len", "pred_len", "seed", "status",
                         "mse", "mae", "params", "epochs", "seconds_per_epoch",
                         "paper_mse", "paper_mae", "paper_seq_len", "delta_mse", "delta_mae"])
        for model, dataset, horizon in grid:
            log = logs / f"{model}_{dataset}_336_{horizon}.log"
            status, mse, mae, params, epochs, seconds = read_log(log)
            ref = references[model, dataset, horizon]
            paper_mse, paper_mae = ref["paper_mse"], ref["paper_mae"]
            comparable = status == "completed" and ref["paper_seq_len"] == "336"
            writer.writerow([model, dataset, 336, horizon, 2021, status, mse, mae,
                             params, epochs, seconds, paper_mse, paper_mae,
                             ref["paper_seq_len"],
                             f"{float(mse) - float(paper_mse):+.6f}" if comparable else "",
                             f"{float(mae) - float(paper_mae):+.6f}" if comparable else ""])
    return int(any(read_log(logs / f"{m}_{d}_336_{h}.log")[0] != "completed"
                   for m, d, h in grid)) if not args.summarize else 0


if __name__ == "__main__":
    sys.exit(main())
