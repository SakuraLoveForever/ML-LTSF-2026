"""Unified GPU benchmark driver for task 5 (system experiments & ablation evaluation).

Runs the experiment matrix frozen in 02_Experiments/protocol.md on a single GPU:

  main        6 models x 4 datasets x 4 horizons (seq_len=336, seed 2021)
  ablation    DLinear -> +A -> +B -> +A+B
  freqloss    MS-MixLinear with the optional frequency-domain loss
  switches    2^3 grid over (revin, multiscale, freq_filter) plus channel mixer
  seeds       the ablation ladder repeated with seeds 2022 and 2023
  sensitivity seq_len in {96, 192, 336, 512}

Every run gets its own working directory on the scratch drive so that
checkpoints / results / test_results never accumulate in the repository.
Runs are identified by a configuration signature, so an interrupted sweep can be
resumed without repeating finished work.  Identical computations are executed
once and then referenced by every table row that needs them, so no model can
silently inherit another model's numbers.

Usage:
    python scripts/run_benchmark.py --phase main
    python scripts/run_benchmark.py --phase all --max-seconds 7200
    python scripts/run_benchmark.py --dry-run --phase ablation
"""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = Path(os.environ.get("ML_BENCH_OUT", r"E:\ml-ltsf-runs"))
DEFAULT_DATASET = REPO / "dataset"

SEEDS = (2021, 2022, 2023)
HORIZONS = (96, 192, 336, 720)
SEQ_LENS = (96, 192, 336, 512)

# Frozen dataset settings.  Learning rate / batch size follow the official
# scripts/EXP-LongForecasting/Linear/*.sh, identical to the baselines member 2
# already produced on CPU.
DATA = {
    "ETTh1": dict(file="ETTh1.csv", loader="ETTh1", freq="h", enc_in=7, bs=32, lr=0.005),
    "ETTh2": dict(file="ETTh2.csv", loader="ETTh2", freq="h", enc_in=7, bs=32, lr=0.05),
    "ETTm1": dict(file="ETTm1.csv", loader="ETTm1", freq="t", enc_in=7, bs=8, lr=0.0001),
    "Weather": dict(file="weather.csv", loader="custom", freq="t", enc_in=21, bs=16, lr=0.0001),
}

# Autoformer keeps the repository defaults recorded by member 2.
AUTO_LR = 0.0001
AUTO_BS = 32

# The cross-model efficiency table is a timing probe, not a training run.
# Every model is measured for the same number of epochs under the same
# settings, and the steady-state epoch time (the last epoch) is reported
# next to the mean, so the first-epoch warm-up does not bias the
# comparison.  The probe writes to its own runs root and never shares an
# index with the accuracy runs, so it cannot reuse their numbers.
EFFICIENCY_EPOCHS = 2

# Seconds to wait before the end-of-run GPU snapshot is taken.  nvidia-smi
# reports the utilization of the last sampling window, so a snapshot taken
# immediately after the training process exited still shows that process'
# own tail; half a second later the card is back at the idle baseline.
GPU_SETTLE_SECONDS = 2.0

# The efficiency probe is a timing measurement: it is only valid on a card
# that nothing else is using.  Before every probe run the driver waits until
# the card is quiet, so a game or another application cannot silently inflate
# the epoch times that the cross-model comparison is built on.
#
# The two thresholds were calibrated on this machine.  With the desktop alone
# (window manager, wallpaper, a browser and this app) the card reports 13 to
# 15 percent utilization, while a game pushes it to 26 percent and up; the
# idle gate therefore opens below 18 percent and a measurement is discarded
# above 24 percent.  The desktop stays part of the environment every row was
# measured in, while a competing application is kept out.
IDLE_UTILIZATION_PCT = 18
# At least this much VRAM has to stay free, otherwise the transformer arm
# competes with the other application for memory and can fail outright.
IDLE_MEMORY_HEADROOM_MB = 4000
# A probe whose card was busy at the start or at the end was measured under
# contention; it is measured again instead of being reported.
CONTENDED_UTILIZATION_PCT = 24
# How long a single probe run waits for the card to become quiet.
IDLE_WAIT_SECONDS = 900

# Main comparison models, cheapest first so an interrupted sweep still leaves
# complete per-model rows in the summary table.
MAIN_MODELS = ("Linear", "DLinear", "NLinear", "RLinear", "MS_MixLinear", "Autoformer")

# MS-MixLinear is the full model in the main comparison: every module of
# improvement A plus the channel mixer of improvement B are enabled.
FULL_SWITCHES = dict(revin=1, ms=1, ff=1, chmix=1)

# Ablation ladder from the task outline: DLinear -> +A -> +B -> +A+B.
# use_revin / use_multiscale / use_freq_filter belong to improvement A,
# use_chmix belongs to improvement B.
ABLATION_ARMS = {
    "DLinear": dict(model="DLinear", revin=0, ms=0, ff=0, chmix=0),
    "DLinear_A": dict(model="DLinear_A", revin=1, ms=1, ff=1, chmix=0),
    "DLinear_B": dict(model="DLinear_B", revin=0, ms=0, ff=0, chmix=1),
    "MS_MixLinear": dict(model="MS_MixLinear", revin=1, ms=1, ff=1, chmix=1),
}


def switch_grid():
    """Full 2^3 grid over (revin, multiscale, freq_filter) plus the two
    channel-mixing variants, as required by 02_Experiments/protocol.md."""
    arms = {}
    for revin in (0, 1):
        for ms in (0, 1):
            for ff in (0, 1):
                arms["MS_sw_{}{}{}".format(revin, ms, ff)] = dict(
                    model="MS_MixLinear", revin=revin, ms=ms, ff=ff, chmix=0)
    arms["MS_sw_111_b1"] = dict(model="MS_MixLinear", revin=1, ms=1, ff=1, chmix=1)
    arms["MS_sw_000_b1"] = dict(model="MS_MixLinear", revin=0, ms=0, ff=0, chmix=1)
    return arms


SWITCH_GRID = switch_grid()

# Configurations whose weights and prediction arrays are handed over to
# member 6 for plotting: the six main models and the four ablation arms.
KEY_IDENTITIES = frozenset([
    "Linear", "NLinear", "RLinear", "Autoformer",
    "DLinearFam:0:0:0:0", "DLinearFam:1:1:1:0",
    "DLinearFam:0:0:0:1", "DLinearFam:1:1:1:1",
])


def arch_identity(spec):
    """Canonical identity of the forward computation.

    DLinear, DLinear_A, DLinear_B and MS_MixLinear are one family, so they are
    identified by their effective module switches only: DLinear_A is
    MS_MixLinear without the channel mixer, and all of them collapse to plain
    DLinear when every switch is off (see tests/test_ms_mixlinear.py).
    Linear, NLinear, RLinear and Autoformer are separate architectures and
    must never share a result with another model.
    """
    model = spec["model"]
    if model in ("Linear", "NLinear", "RLinear", "Autoformer"):
        return model
    # DLinear_B is DLinear plus the channel mixer, which is numerically
    # identical to MS_MixLinear(0,0,0,1); the shared key lets the driver run
    # that computation once instead of twice.
    return "DLinearFam:{}:{}:{}:{}".format(
        spec["revin"], spec["ms"], spec["ff"], spec["chmix"])


def signature(spec):
    """Configuration fingerprint; identical computations are never run twice."""
    # freq is a fixed function of dataset, so it is recorded per run but
    # deliberately kept out of the key: the key must stay byte-identical to
    # the one already written into index.json, or a resumed sweep would redo
    # finished work.
    keys = ("arch", "freq_loss", "freq_loss_weight", "dataset", "seq_len",
            "pred_len", "seed", "lr", "bs")
    return json.dumps({k: spec.get(k) for k in keys}, sort_keys=True)


def run_id(spec):
    parts = [
        spec["phase"], spec["arm"], spec["dataset"],
        "sl{}".format(spec["seq_len"]), "pl{}".format(spec["pred_len"]),
        "seed{}".format(spec["seed"]),
    ]
    if spec.get("freq_loss"):
        parts.append("fl{}".format(spec["freq_loss_weight"]))
    return "_".join(str(p) for p in parts)


def make_spec(phase, arm, cfg, dataset, seq_len, pred_len, seed,
              freq_loss=0, freq_loss_weight=0.8, model=None, lr=None, bs=None,
              train_epochs=10):
    ds = DATA[dataset]
    is_auto = (model or cfg.get("model")) == "Autoformer"
    spec = dict(
        phase=phase,
        arm=arm,
        model=model or cfg.get("model"),
        revin=cfg.get("revin", 0),
        ms=cfg.get("ms", 0),
        ff=cfg.get("ff", 0),
        chmix=cfg.get("chmix", 0),
        freq_loss=int(freq_loss),
        freq_loss_weight=freq_loss_weight,
        dataset=dataset,
        seq_len=seq_len,
        pred_len=pred_len,
        seed=seed,
        freq=ds["freq"],
        lr=(AUTO_LR if is_auto else ds["lr"]) if lr is None else lr,
        bs=(AUTO_BS if is_auto else ds["bs"]) if bs is None else bs,
        individual=0,
        train_epochs=train_epochs,
    )
    spec["arch"] = arch_identity(spec)
    spec["run_id"] = run_id(spec)
    spec["sig"] = signature(spec)
    # Prediction arrays are only kept for the runs member 6 needs to draw the
    # curves: the six main models and the four ablation arms at seed 2021.
    # Every other run would write hundreds of megabytes for nothing.
    spec["save_arrays"] = (spec["arch"] in KEY_IDENTITIES
                            and spec["seed"] == 2021
                            and phase in ("main", "ablation"))
    return spec


def build_matrix(phase, datasets, horizons, models=None, seq_lens=SEQ_LENS, seeds=SEEDS):
    specs = []
    if phase in ("main", "all"):
        for model in (models or MAIN_MODELS):
            cfg = dict(model=model)
            if model == "MS_MixLinear":
                cfg.update(FULL_SWITCHES)
            for dataset in datasets:
                for pred_len in horizons:
                    specs.append(make_spec("main", model, cfg, dataset, 336, pred_len,
                                            2021, model=model))
    if phase in ("ablation", "all"):
        for arm, cfg in ABLATION_ARMS.items():
            for dataset in datasets:
                for pred_len in horizons:
                    specs.append(make_spec("ablation", arm, cfg, dataset, 336,
                                            pred_len, 2021))
    if phase in ("freqloss", "all"):
        for dataset in datasets:
            for pred_len in horizons:
                cfg = ABLATION_ARMS["MS_MixLinear"]
                specs.append(make_spec("freqloss", "MS_MixLinear_freq", cfg, dataset,
                                        336, pred_len, 2021, freq_loss=1))
    if phase in ("switches", "all"):
        for arm, cfg in SWITCH_GRID.items():
            for dataset in datasets:
                for pred_len in horizons:
                    specs.append(make_spec("switches", arm, cfg, dataset, 336,
                                            pred_len, 2021))
    if phase in ("seeds", "all"):
        for arm, cfg in ABLATION_ARMS.items():
            for seed in seeds:
                if seed == 2021:
                    continue
                for dataset in datasets:
                    for pred_len in horizons:
                        specs.append(make_spec("seeds", arm, cfg, dataset, 336,
                                                pred_len, seed))
    if phase in ("efficiency",):
        # Cross-model efficiency comparison.  protocol.md requires every model
        # to be re-measured on the same hardware under the same run settings,
        # so this phase is meant to be executed serially on an idle GPU into
        # its own runs root and then passed to parse_results.py as
        # --efficiency-root.
        #
        # The models are measured round by round: for one workload all six
        # models follow each other, so no model is measured an hour apart
        # from another and the comparison rests on one measurement window.
        rounds = OrderedDict()
        for model in MAIN_MODELS:
            cfg = dict(model=model)
            if model == "MS_MixLinear":
                cfg.update(FULL_SWITCHES)
            for dataset in datasets:
                for pred_len in horizons:
                    rounds.setdefault((dataset, pred_len), []).append(
                        make_spec("efficiency", model, cfg, dataset, 336,
                                  pred_len, 2021, model=model,
                                  train_epochs=EFFICIENCY_EPOCHS))
        for key in rounds:
            specs.extend(rounds[key])
    if phase in ("sensitivity", "all"):
        for model in ("DLinear", "MS_MixLinear"):
            cfg = dict(model=model)
            if model == "MS_MixLinear":
                cfg.update(FULL_SWITCHES)
            for dataset in datasets:
                for seq_len in seq_lens:
                    for pred_len in horizons:
                        specs.append(make_spec("sensitivity", model, cfg, dataset,
                                                seq_len, pred_len, 2021, model=model))
    return specs


def build_command(spec, root_path, checkpoints):
    cmd = [
        sys.executable, "-u", str(REPO / "run_longExp.py"),
        "--is_training", "1",
        "--root_path", str(root_path) + os.sep,
        "--data_path", DATA[spec["dataset"]]["file"],
        "--model_id", "{}_{}_{}".format(spec["dataset"], spec["seq_len"], spec["pred_len"]),
        "--model", spec["model"],
        "--data", DATA[spec["dataset"]]["loader"],
        "--features", "M",
        "--freq", DATA[spec["dataset"]]["freq"],
        "--seq_len", str(spec["seq_len"]),
        "--pred_len", str(spec["pred_len"]),
        "--enc_in", str(DATA[spec["dataset"]]["enc_in"]),
        "--dec_in", str(DATA[spec["dataset"]]["enc_in"]),
        "--c_out", str(DATA[spec["dataset"]]["enc_in"]),
        "--itr", "1",
        "--num_workers", "0",
        "--batch_size", str(spec["bs"]),
        "--learning_rate", str(spec["lr"]),
        "--seed", str(spec["seed"]),
        "--train_epochs", str(spec.get("train_epochs", 10)),
        "--patience", "3",
        "--checkpoints", str(checkpoints) + os.sep,
        "--des", "task5",
    ]
    if spec["model"] in ("DLinear_A", "DLinear_B", "MS_MixLinear"):
        cmd += ["--use_revin", str(spec["revin"]),
                "--use_multiscale", str(spec["ms"]),
                "--use_freq_filter", str(spec["ff"]),
                "--use_chmix", str(spec["chmix"])]
    if spec["freq_loss"]:
        cmd += ["--use_freq_loss", "1",
                "--freq_loss_weight", str(spec["freq_loss_weight"])]
    return cmd


def hardware_info():
    info = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_count"] = torch.cuda.device_count()
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader"], text=True, timeout=15).strip()
        info["nvidia_smi"] = out.replace("\n", "; ")
    except Exception:
        pass
    return info


def gpu_context(settle=0.0):
    """Snapshot of what else was using the card while a run was timed.

    protocol.md requires the cross-model efficiency comparison to be measured
    on the same hardware under the same run settings.  When another process
    shares the GPU the epoch times are inflated, so the state of the card is
    recorded next to every measurement instead of being assumed.

    nvidia-smi reports the utilization of the last sampling window, so a
    snapshot taken right after the training process exited still shows that
    process' own tail (measured: 99 percent a moment after exit, back to the
    idle baseline half a second later).  Reading that as contention would
    mark every run as "the card was busy" even when the run was the only
    thing on it.  settle waits for that tail to disappear before sampling.
    """
    if settle > 0:
        time.sleep(settle)
    context = {}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True, timeout=15).strip()
        parts = [p.strip() for p in out.split(",")]
        context["utilization_pct"] = int(parts[0])
        context["memory_used_mb"] = int(parts[1])
        context["memory_total_mb"] = int(parts[2])
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True, timeout=15).strip()
        pids = [p.strip() for p in out.splitlines() if p.strip()]
        # On Windows the display driver lists every desktop process here, so
        # this count says nothing about who owns the GPU.  It is recorded as a
        # raw number only; the contention signal is utilization and memory.
        context["wddm_compute_app_count"] = len(pids)
    except Exception:
        pass
    return context


def gpu_snapshot():
    """Utilization and memory of the card at this moment."""
    snapshot = {}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], text=True, timeout=15).strip()
        parts = [p.strip() for p in out.split(",")]
        snapshot["utilization_pct"] = int(parts[0])
        snapshot["memory_used_mb"] = int(parts[1])
        snapshot["memory_total_mb"] = int(parts[2])
    except Exception:
        pass
    return snapshot


def card_is_idle(snapshot=None, max_utilization=IDLE_UTILIZATION_PCT):
    """True when nothing else is using the card.

    Two conditions have to hold: the card is not busy any more and enough
    VRAM is free for the next run.  A missing reading is never read as
    idle: without a measurement there is no way to tell a free card from a
    busy one, and a wrong "idle" would silently produce timings that
    cannot be compared with the other models.
    """
    if snapshot is None:
        snapshot = gpu_snapshot()
    utilization = snapshot.get("utilization_pct")
    if utilization is None:
        return False
    if utilization > max_utilization:
        return False
    used = snapshot.get("memory_used_mb")
    total = snapshot.get("memory_total_mb")
    if used is not None and total is not None:
        if total - used < IDLE_MEMORY_HEADROOM_MB:
            return False
    return True


def wait_for_idle_gpu(timeout=IDLE_WAIT_SECONDS, poll=15, label="",
                       max_utilization=IDLE_UTILIZATION_PCT):
    """Block until the card is quiet enough to take a timing measurement.

    Returns (idle, waited_seconds).  When the timeout expires the card was
    never quiet, and the caller must not measure anything: an epoch time
    taken while another application uses the GPU cannot be compared with
    the other models.
    """
    deadline = time.time() + timeout
    waited = 0.0
    reported = -1.0
    while True:
        snapshot = gpu_snapshot()
        if card_is_idle(snapshot, max_utilization):
            if waited:
                print("gpu idle after {:.0f}s{}".format(
                    waited, (" for " + label) if label else ""), flush=True)
            return True, round(waited, 1)
        if time.time() >= deadline:
            print("gpu still busy after {:.0f}s{}: {}".format(
                waited, (" for " + label) if label else "",
                json.dumps(snapshot)), flush=True)
            return False, round(waited, 1)
        if waited - reported >= 60:
            reported = waited
            print("waiting for an idle gpu: {}".format(
                json.dumps(snapshot)), flush=True)
        time.sleep(poll)
        waited += poll


def source_fingerprint():
    """Content hash of the sources that define the measured computation.

    Git is not installed in this environment, so a commit id cannot be recorded;
    this hash identifies the exact code revision in the same spirit.
    """
    digest = hashlib.sha256()
    files = [REPO / "run_longExp.py", REPO / "exp" / "exp_main.py"]
    files += sorted((REPO / "models").glob("*.py"))
    files += sorted((REPO / "data_provider").glob("*.py"))
    for path in files:
        try:
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
        except Exception:
            continue
    return digest.hexdigest()[:16]


def git_revision(repo=None):
    """Commit id of the tree the run was measured from.

    protocol.md asks for the code revision next to every measurement, so a
    run can be traced back to the exact code that produced it.  When the
    sources are a git checkout the commit id is recorded; when they are not,
    the field stays empty and the source fingerprint identifies the code.
    """
    repo = repo or REPO
    if not (repo / ".git").exists():
        return ""
    for candidate in (shutil.which("git"), r"C:\Program Files\Git\cmd\git.exe"):
        if not candidate:
            continue
        try:
            out = subprocess.check_output([candidate, "rev-parse", "HEAD"],
                                          cwd=str(repo), text=True,
                                          timeout=15).strip()
        except Exception:
            continue
        if out:
            return out
    return ""


def find_artifacts(work):
    artifacts = {}
    for path in (work / "results").glob("*/*.npy"):
        artifacts[path.name] = str(path)
    for path in (work / "checkpoints").glob("*/*.pth"):
        artifacts["checkpoint"] = str(path)
    return artifacts


def load_index(path):
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def write_reuse_meta(spec, source, out_root, fingerprint, hardware):
    """Record a table slot that reuses an already measured computation.

    The slot gets its own meta.json so every row of every table can be
    traced back to a run directory, while the measured numbers, the
    checkpoint and the prediction arrays stay with the run that produced
    them.
    """
    work = out_root / spec["run_id"]
    work.mkdir(parents=True, exist_ok=True)
    meta = dict(spec)
    for field in ("mse", "mae", "params", "epochs_run", "seconds_per_epoch",
                  "best_epoch", "best_vali_loss", "peak_vram_mb",
                  "peak_vram_reserved_mb", "wall_seconds", "cmd", "config",
                  "artifacts", "log", "work", "git_rev"):
        if field in source:
            meta[field] = source[field]
    meta["reused_from"] = source.get("run_id")
    meta["status"] = "completed"
    meta["source_fingerprint"] = fingerprint
    meta["hardware"] = hardware
    meta["signature"] = spec["sig"]
    meta["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (work / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def store_entry(index, index_path, sig, entry, lock=None):
    """Write one run into the index, serialized when workers share it."""
    if lock is None:
        index[sig] = entry
        index_path.write_text(json.dumps(index, indent=1), encoding="utf-8")
    else:
        # Parallel workers share one index; the lock keeps a completed entry
        # from being overwritten by a racing writer.
        with lock:
            index[sig] = entry
            index_path.write_text(json.dumps(index, indent=1), encoding="utf-8")


def run_one(spec, out_root, root_path, index_path, index, timeout=7200,
            fingerprint=None, hardware=None, lock=None, abort_event=None,
            idle_wait=IDLE_WAIT_SECONDS, revision=None,
            idle_pct=IDLE_UTILIZATION_PCT,
            contended_pct=CONTENDED_UTILIZATION_PCT):
    work = out_root / spec["run_id"]
    log_path = work / "run.log"
    checkpoints = work / "checkpoints"
    meta_path = work / "meta.json"
    sig = spec["sig"]

    prior = index.get(sig)
    if prior and prior.get("status") == "completed" and prior.get("log") \
            and Path(prior["log"]).exists():
        # Identical computation already measured: reuse it instead of
        # training again, but still record a row for this table slot.
        meta = dict(spec)
        for field in ("mse", "mae", "params", "epochs_run", "seconds_per_epoch",
                      "best_epoch", "best_vali_loss", "peak_vram_mb",
                      "peak_vram_reserved_mb", "wall_seconds", "cmd", "config",
                      "artifacts", "log", "work", "git_rev"):
            if field in prior:
                meta[field] = prior[field]
        meta["reused_from"] = prior.get("run_id")
        meta["status"] = "completed"
        meta["source_fingerprint"] = fingerprint
        meta["hardware"] = hardware
        meta["signature"] = sig
        work.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return "reused", meta

    work.mkdir(parents=True, exist_ok=True)

    if spec.get("phase") == "efficiency":
        # The efficiency sheet compares epoch times across models, so a
        # measurement is only valid while the card belongs to this run alone.
        idle, waited = wait_for_idle_gpu(timeout=idle_wait,
                                         label=spec["run_id"],
                                         max_utilization=idle_pct)
        if not idle:
            # Nothing is measured on a busy card: the row is recorded as
            # skipped so that the next pass measures it again.
            if abort_event is not None:
                abort_event.set()
            meta = dict(spec)
            meta.update(status="skipped_busy", returncode=-1,
                        reason="the card was busy, the run was not measured",
                        idle_wait_seconds=waited, wall_seconds=0.0,
                        log=str(log_path), config=str(work / "config.json"),
                        work=str(work),
                        finished_at=time.strftime("%Y-%m-%d %H:%M:%S"))
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            store_entry(index, index_path, sig, dict(
                run_id=spec["run_id"], log=str(log_path), meta=str(meta_path),
                work=str(work), status="skipped_busy", mse="", mae="",
                params="", epochs_run=0, seconds_per_epoch="", best_epoch="",
                best_vali_loss="", peak_vram_mb="", peak_vram_reserved_mb="",
                wall_seconds=0.0, cmd=[], config=str(work / "config.json"),
                artifacts={}), lock=lock)
            return "skipped_busy", meta

    cmd = build_command(spec, root_path, checkpoints)
    # Per-batch PDF plots are skipped for speed; prediction arrays are kept
    # only for the headline configurations that member 6 needs for plotting.
    env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="4",
               PYTHONUNBUFFERED="1", LTSF_SKIP_VISUAL="1",
               LTSF_SAVE_ARRAYS="1" if spec.get("save_arrays") else "0")

    started = time.time()
    # The start snapshot can still see the tail of the previous run (the
    # probe runs serially), so it waits for the same settle period.
    gpu_state = gpu_context(settle=GPU_SETTLE_SECONDS)
    status, returncode = "failed", -1
    try:
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            log.write("COMMAND: {}\n\n".format(" ".join(cmd)))
            completed = subprocess.run(cmd, cwd=str(work), stdout=log,
                                       stderr=subprocess.STDOUT, env=env,
                                       timeout=timeout)
        returncode = completed.returncode
        status = "completed" if returncode == 0 else "failed"
    except subprocess.TimeoutExpired:
        status = "timeout"
    except Exception as exc:  # noqa: BLE001
        status = "failed"
        with log_path.open("a", encoding="utf-8", errors="replace") as log:
            log.write("\nDRIVER ERROR: {!r}\n".format(exc))
    finally:
        config_path = work / "config.json"
        config_path.write_text(json.dumps({
            "run_id": spec["run_id"], "arch": spec["arch"], "spec": spec,
            "command": cmd,
        }, indent=2), encoding="utf-8")

    wall = time.time() - started
    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    mse = re.search(r"^mse:([^,]+), mae:(\S+)", text, re.M)
    params = re.search(r"^params:(\d+)", text, re.M)
    epochs = [float(x) for x in re.findall(r"^Epoch: \d+ cost time: ([\d.]+)", text, re.M)]
    vram = re.search(r"^peak_vram_mb:([\d.]+)", text, re.M)
    vram_reserved = re.search(r"^peak_vram_reserved_mb:([\d.]+)", text, re.M)
    best_epoch = re.search(r"^best_epoch:(\d+)", text, re.M)
    best_vali = re.search(r"^best_vali_loss:([\d.]+)", text, re.M)

    gpu_context_end = gpu_context(settle=GPU_SETTLE_SECONDS)
    contended = False
    if spec.get("phase") == "efficiency":
        # Our own tail is gone after the settle period, so a card that is
        # still busy belongs to somebody else: the timing of this run is
        # not comparable and the row is measured again on the next pass.
        contended = any(value is not None and value > contended_pct
                        for value in (gpu_state.get("utilization_pct"),
                                      gpu_context_end.get("utilization_pct")))
        if contended and status == "completed":
            status = "contended"

    meta = dict(
        spec, status=status, returncode=returncode, wall_seconds=round(wall, 2),
        mse=float(mse.group(1)) if mse else "",
        mae=float(mse.group(2)) if mse else "",
        params=int(params.group(1)) if params else "",
        epochs_run=len(epochs),
        seconds_per_epoch=round(sum(epochs) / len(epochs), 4) if epochs else "",
        seconds_per_epoch_last=round(epochs[-1], 4) if epochs else "",
        best_epoch=int(best_epoch.group(1)) if best_epoch else "",
        best_vali_loss=float(best_vali.group(1)) if best_vali else "",
        peak_vram_mb=float(vram.group(1)) if vram else "",
        peak_vram_reserved_mb=float(vram_reserved.group(1)) if vram_reserved else "",
        log=str(log_path),
        config=str(config_path),
        cmd=cmd,
        work=str(work),
        artifacts=find_artifacts(work),
        source_fingerprint=fingerprint,
        git_rev=revision or "",
        hardware=hardware,
        gpu_context=gpu_state,
        gpu_context_end=gpu_context_end,
        contended=contended,
        finished_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    entry = dict(run_id=spec["run_id"], log=str(log_path), meta=str(meta_path),
                 work=str(work), status=status, mse=meta["mse"], mae=meta["mae"],
                 params=meta["params"], epochs_run=meta["epochs_run"],
                 seconds_per_epoch=meta["seconds_per_epoch"],
                 best_epoch=meta["best_epoch"],
                 best_vali_loss=meta["best_vali_loss"],
                 peak_vram_mb=meta["peak_vram_mb"],
                 peak_vram_reserved_mb=meta["peak_vram_reserved_mb"],
                 wall_seconds=meta["wall_seconds"], cmd=cmd,
                 config=str(config_path), artifacts=meta["artifacts"])
    store_entry(index, index_path, sig, entry, lock=lock)
    return status, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", default="all",
                        choices=["main", "ablation", "switches", "freqloss", "seeds",
                                 "sensitivity", "efficiency", "all"])
    parser.add_argument("--datasets", nargs="+", default=list(DATA), choices=list(DATA))
    parser.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--seq-lens", nargs="+", type=int, default=list(SEQ_LENS))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT))
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET))
    parser.add_argument("--max-seconds", type=float, default=0,
                        help="stop starting new runs after this many seconds")
    parser.add_argument("--timeout", type=float, default=7200)
    parser.add_argument("--workers", type=int, default=1,
                        help="concurrent training processes; Autoformer always "
                             "runs alone because it needs about 2 GB of VRAM")
    parser.add_argument("--idle-wait-seconds", type=float, default=IDLE_WAIT_SECONDS,
                        help="how long a probe waits for the card to become "
                             "idle before it gives up")
    parser.add_argument("--idle-utilization-pct", type=float,
                        default=IDLE_UTILIZATION_PCT,
                        help="utilization at which the card still counts as free")
    parser.add_argument("--contended-utilization-pct", type=float,
                        default=CONTENDED_UTILIZATION_PCT,
                        help="utilization above which a measurement is discarded")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    index_path = out_root / "index.json"
    index = load_index(index_path)

    specs = build_matrix(args.phase, args.datasets, args.horizons, args.models,
                          args.seq_lens, args.seeds)
    if args.dry_run:
        unique = len({spec["sig"] for spec in specs})
        for spec in specs:
            print(spec["run_id"], "|", spec["model"], "|", spec["dataset"],
                  "| sl", spec["seq_len"], "pl", spec["pred_len"],
                  "| seed", spec["seed"], "| lr", spec["lr"], "bs", spec["bs"],
                  "| r{}m{}f{}c{}".format(spec["revin"], spec["ms"], spec["ff"], spec["chmix"]),
                  "| fl", spec["freq_loss"], "| arch", spec["arch"])
        print("total runs:", len(specs), "| unique computations:", unique)
        return 0

    fingerprint = source_fingerprint()
    revision = git_revision()
    hardware = hardware_info()
    print("hardware:", json.dumps(hardware, ensure_ascii=False))
    print("source fingerprint:", fingerprint)
    print("code revision:", revision or "not a git checkout")

    started = time.time()
    counts = {"completed": 0, "failed": 0, "timeout": 0, "reused": 0, "budget": 0}
    lock = threading.Lock()
    abort_busy = threading.Event()

    # The matrix contains 592 table slots but only 464 distinct computations.
    # Grouping by signature before scheduling guarantees that a computation is
    # trained exactly once, no matter how many slots refer to it, and keeps two
    # workers from picking up the same signature at the same time.
    groups = OrderedDict()
    for spec in specs:
        groups.setdefault(spec["sig"], []).append(spec)

    pending = []
    for sig, members in groups.items():
        prior = index.get(sig)
        if prior and prior.get("status") == "completed" and prior.get("log") \
                and Path(prior["log"]).exists():
            for member in members:
                meta_path = out_root / member["run_id"] / "meta.json"
                # The run that produced the numbers keeps its own meta.json;
                # only the slots that borrow them get a reuse record.
                if not meta_path.exists():
                    write_reuse_meta(member, prior, out_root, fingerprint, hardware)
            counts["reused"] += len(members)
            print("[reuse] {} <- {}".format(members[0]["run_id"], prior.get("run_id")),
                  flush=True)
            continue
        pending.append((sig, members))

    print("groups: {} total, {} to execute".format(len(groups), len(pending)),
          flush=True)

    if args.phase == "efficiency" and pending:
        # The whole point of this phase is a timing comparison between
        # models, so the card has to be free before the first probe starts.
        idle, waited = wait_for_idle_gpu(timeout=args.idle_wait_seconds,
                                         label="the efficiency phase",
                                         max_utilization=args.idle_utilization_pct)
        if not idle:
            print("GPU_BUSY: the efficiency phase needs an idle card, "
                  "nothing was measured", flush=True)
            return 4

    def execute_group(item):
        sig, members = item
        canonical = members[0]
        if args.max_seconds and (time.time() - started) > args.max_seconds:
            return "budget", {}, canonical
        if abort_busy.is_set():
            # The card turned busy during the phase: the remaining probes
            # are not measured, they wait for the next pass.
            return "skipped_busy", {}, canonical
        status, meta = run_one(canonical, out_root, Path(args.dataset_root),
                               index_path, index, timeout=args.timeout,
                               fingerprint=fingerprint, hardware=hardware, lock=lock,
                               abort_event=abort_busy,
                               idle_wait=args.idle_wait_seconds,
                               revision=revision,
                               idle_pct=args.idle_utilization_pct,
                               contended_pct=args.contended_utilization_pct)
        if status == "completed":
            for member in members[1:]:
                write_reuse_meta(member, meta, out_root, fingerprint, hardware)
        return status, meta, canonical

    # Autoformer needs roughly 2 GB of VRAM, the linear family about 20 MB.
    # The transformer therefore gets a lane of its own so two of them can
    # never share the card.
    if args.workers > 1:
        heavy = [g for g in pending if g[1][0]["model"] == "Autoformer"]
        light = [g for g in pending if g[1][0]["model"] != "Autoformer"]
        # The transformer needs its own lane, but only when it is actually
        # scheduled; without it every worker goes to the light models.
        light_workers = max(1, args.workers - 1) if heavy else args.workers
    else:
        heavy = []
        light = list(pending)
        light_workers = 1

    done = 0
    total = len(pending)
    heavy_pool = ThreadPoolExecutor(max_workers=1)
    try:
        with ThreadPoolExecutor(max_workers=light_workers) as light_pool:
            futures = [light_pool.submit(execute_group, item) for item in light]
            futures += [heavy_pool.submit(execute_group, item) for item in heavy]
            for future in futures:
                status, meta, canonical = future.result()
                done += 1
                counts[status] = counts.get(status, 0) + 1
                if status == "completed":
                    counts["reused"] += len(groups[canonical["sig"]]) - 1
                print("[{}/{}] {} -> {} mse={} mae={} s/epoch={} vram={}MB wall={}s".format(
                    done, total, canonical["run_id"], status, meta.get("mse", ""),
                    meta.get("mae", ""), meta.get("seconds_per_epoch", ""),
                    meta.get("peak_vram_mb", ""), meta.get("wall_seconds", "")),
                    flush=True)
    finally:
        heavy_pool.shutdown(wait=True)

    print(json.dumps(counts, indent=1))
    print("elapsed {:.1f} min".format((time.time() - started) / 60.0))
    if args.phase == "efficiency" and (counts.get("skipped_busy")
                                        or counts.get("contended")):
        print("the efficiency phase has rows that were not measured on an "
              "idle card; run it again to measure them", flush=True)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())
