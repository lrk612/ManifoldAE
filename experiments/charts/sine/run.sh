#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MPLBACKEND=Agg
run() { "${PYTHON:-python}" -B -u "$@"; }

for mode in closed open; do
    run control.py "$mode" 2/1 1/1 2/2 2/3
done
run analyze.py
run plot.py
