#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 MPLBACKEND=Agg
run() { "${PYTHON:-python}" -B -u "$@"; }

# 已有权重可通过 MANIFOLDAE_LOG 指定。首次运行仅在缺失时训练标准模型。
root="$(cd ../../.. && pwd)"
export MANIFOLDAE_LOG="${MANIFOLDAE_LOG:-$root/log}"
for system in circle sphere torus mobius klein; do
    base="$MANIFOLDAE_LOG/$system/x64_z64/seed1"
    for stage in phase1 phase2; do
        checkpoint="$base/model.pth"
        if [[ "$stage" == phase2 ]]; then checkpoint="$base/MoE/model.pth"; fi
        if [[ ! -f "$checkpoint" ]]; then
            (cd "$root" && run -m manifolds.run "$system" --stage "$stage" --log-root "$MANIFOLDAE_LOG")
        fi
    done
done

run control.py
run measure.py
run surface.py
run ablate.py
run loop.py
run overlap.py
run plot.py
run plot_overlap.py
