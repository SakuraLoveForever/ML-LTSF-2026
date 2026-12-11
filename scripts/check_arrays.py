# -*- coding: utf-8 -*-
"""Check that the artefacts handed over to member 6 are complete and aligned.

Every key run must provide a checkpoint, a prediction array and a target
array, and those arrays must line up with the exported sample order and the
variable list.  A silent mismatch there would shift every plot by a few
samples, so the check is part of the final delivery run.

    python scripts/check_arrays.py --runs-root RUNS --extra-runs-root AUTO
        --sample-order-dir 02_Experiments/sample_order
        --out-csv 02_Experiments/handoff_check.csv

Exit code 0 means every key run passed.
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

KEY_ARCHES = {
    "Linear", "NLinear", "RLinear", "Autoformer",
    "DLinearFam:0:0:0:0", "DLinearFam:1:1:1:0",
    "DLinearFam:0:0:0:1", "DLinearFam:1:1:1:1",
}


def collect_metas(roots):
    metas = []
    for root in roots:
        root = Path(root)
        if not root.is_dir():
            continue
        for meta_path in sorted(root.glob("*/meta.json")):
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            meta["_meta_path"] = str(meta_path)
            metas.append(meta)
    return metas


def sample_order_index(sample_order_dir):
    """Map (dataset, seq_len, pred_len) to the exported sample order file."""
    index = {}
    directory = Path(sample_order_dir)
    if not directory.is_dir():
        return index
    for path in sorted(directory.glob("sample_order_*.csv")):
        stem = path.stem[len("sample_order_"):]
        try:
            dataset, rest = stem.rsplit("_sl", 1)
            sl, pl = rest.rsplit("_pl", 1)
            index[(dataset, int(sl), int(pl))] = path
        except (IndexError, ValueError):
            continue
    return index


def variables_index(sample_order_dir):
    index = {}
    directory = Path(sample_order_dir)
    if not directory.is_dir():
        return index
    for path in sorted(directory.glob("variables_*.json")):
        stem = path.stem[len("variables_"):]
        try:
            dataset, sl = stem.rsplit("_sl", 1)
            index[(dataset, int(sl))] = path
        except (IndexError, ValueError):
            continue
    return index


def check_run(meta, orders, variables_map):
    row = {
        "run_id": meta.get("run_id", ""),
        "phase": meta.get("phase", ""),
        "arm": meta.get("arm", ""),
        "dataset": meta.get("dataset", ""),
        "seq_len": meta.get("seq_len", ""),
        "pred_len": meta.get("pred_len", ""),
        "seed": meta.get("seed", ""),
        "arch": meta.get("arch", ""),
        "reused_from": meta.get("reused_from", ""),
        "checkpoint_pth": meta.get("artifacts", {}).get("checkpoint", ""),
        "pred_npy": meta.get("artifacts", {}).get("pred.npy", ""),
        "true_npy": meta.get("artifacts", {}).get("true.npy", ""),
        "shape": "",
        "n_samples": "",
        "sample_order_rows": "",
        "channels": "",
        "variables": "",
        "status": "ok",
        "problem": "",
    }
    problems = []

    if not row["checkpoint_pth"] or not os.path.isfile(row["checkpoint_pth"]):
        problems.append("missing checkpoint")
    for key in ("pred_npy", "true_npy"):
        if not row[key] or not os.path.isfile(row[key]):
            problems.append("missing " + key)

    if not problems:
        pred = np.load(row["pred_npy"], mmap_mode="r")
        true = np.load(row["true_npy"], mmap_mode="r")
        if pred.shape != true.shape:
            problems.append("pred/true shape mismatch")
        if len(pred.shape) != 3:
            problems.append("array is not [sample, pred_len, channel]")
        else:
            row["shape"] = "x".join(str(v) for v in pred.shape)
            row["n_samples"] = pred.shape[0]
            row["channels"] = pred.shape[2]
            if pred.shape[1] != row["pred_len"]:
                problems.append("pred_len mismatch")

    key = (row["dataset"], row["seq_len"], row["pred_len"])
    order_path = orders.get(key)
    if order_path is None:
        problems.append("no sample order for this cell")
    else:
        with order_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = sum(1 for _ in csv.DictReader(handle))
        row["sample_order_rows"] = rows
        if row["n_samples"] != "" and rows != row["n_samples"]:
            problems.append("sample order rows != array samples")

    var_path = variables_map.get((row["dataset"], row["seq_len"]))
    if var_path is None:
        problems.append("no variables file")
    else:
        variables = json.loads(var_path.read_text(encoding="utf-8")).get("variables", [])
        row["variables"] = str(len(variables))
        if row["channels"] != "" and len(variables) != row["channels"]:
            problems.append("channel count != variables count")

    if problems:
        row["status"] = "problem"
        row["problem"] = "; ".join(problems)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-root", nargs="+", required=True)
    parser.add_argument("--extra-runs-root", nargs="*", default=[])
    parser.add_argument("--sample-order-dir", default="02_Experiments/sample_order")
    parser.add_argument("--out-csv", default="")
    args = parser.parse_args()

    roots = list(args.runs_root) + list(args.extra_runs_root)
    metas = collect_metas(roots)
    wanted = [m for m in metas
              if m.get("status") == "completed"
              and m.get("arch") in KEY_ARCHES
              and m.get("seed") == 2021
              and m.get("phase") in ("main", "ablation")]

    orders = sample_order_index(args.sample_order_dir)
    variables_map = variables_index(args.sample_order_dir)

    rows = [check_run(m, orders, variables_map) for m in wanted]
    problems = [r for r in rows if r["status"] != "ok"]
    print("key runs:", len(rows), "| problems:", len(problems))
    for row in problems:
        print("  PROBLEM", row["run_id"], "|", row["problem"])

    if args.out_csv:
        out = Path(args.out_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["run_id"])
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        print("wrote", out)

    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
