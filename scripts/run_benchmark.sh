#!/usr/bin/env bash
# =============================================================================
#  Task 5 - batch benchmark driver (Linux / macOS).
#
#  Usage:
#    scripts/run_benchmark.sh                        # full matrix
#    scripts/run_benchmark.sh main                   # main comparison only
#    scripts/run_benchmark.sh all --datasets ETTh1 --horizons 96
#    scripts/run_benchmark.sh all --workers 4        # 4 concurrent runs
#    scripts/run_benchmark.sh efficiency --out-root ./ml-ltsf-eff
#
#  The python interpreter is taken from PYTHON (default: python3).
#  Every run keeps its own working directory under ML_BENCH_OUT, so the sweep
#  can be interrupted and resumed without repeating finished work.
# =============================================================================
set -euo pipefail

PYTHON="${PYTHON:-python3}"
ML_BENCH_OUT="${ML_BENCH_OUT:-$PWD/ml-ltsf-runs}"

PHASE="${1:-all}"
if [ "$#" -gt 0 ]; then shift; fi

echo "[run_benchmark] phase=$PHASE out=$ML_BENCH_OUT"
"$PYTHON" -u "$(dirname "$0")/run_benchmark.py" \
  --phase "$PHASE" --out-root "$ML_BENCH_OUT" "$@"

echo "[run_benchmark] sweep finished, parsing results ..."
if [ -n "${ML_BENCH_EXTRA_ROOT:-}" ]; then
  "$PYTHON" -u "$(dirname "$0")/parse_results.py" \
    --runs-root "$ML_BENCH_OUT" --extra-runs-root "$ML_BENCH_EXTRA_ROOT"
else
  "$PYTHON" -u "$(dirname "$0")/parse_results.py" --runs-root "$ML_BENCH_OUT"
fi
