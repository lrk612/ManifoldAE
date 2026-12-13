#!/usr/bin/env bash
# CPU diagnostics for K4D2 models trained by python -m manifolds.run <system>.
# Optional MANIFOLDAE_LOG points to the directory containing the four system folders.
set -euo pipefail
if [[ -n "${MANIFOLDAE_LOG:-}" ]]; then
    MANIFOLDAE_LOG=$(cd "$MANIFOLDAE_LOG" && pwd)
    export MANIFOLDAE_LOG
fi
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
run() { "${PYTHON:-python}" -B -u "$@"; }
for n in 256 512; do
    run folds.py "$n" sphere torus klein mobius
    run seams.py "$n" sphere torus klein mobius
done
run verify.py
run orientation.py 512
run disk.py 65536 262144
run figure.py
run foldplot.py
