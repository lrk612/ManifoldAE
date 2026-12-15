#!/usr/bin/env bash
# Run after the origin experiment. Use a separate directory for each training arm.
set -euo pipefail
py=${PYTHON:-python}
for seed in 11 17 23 29; do
    for name in circle sphere torus mobius klein; do
        args=("$name" --seed "$seed")
        "$py" -B cross_derivative.py crossInv "${args[@]}"
        "$py" -B cross_derivative.py crossGuard "${args[@]}" --interior
        "$py" -B cross_check.py crossEval crossInv "${args[@]}"
        "$py" -B cross_check.py crossGuard crossGuard "${args[@]}"
        "$py" -B cross_domain.py crossDomain crossInv crossGuard "${args[@]}"
        if [[ $seed != 29 ]]; then
            "$py" -B cross_baseline.py crossMatched "${args[@]}"
            "$py" -B cross_sample.py crossGen crossInv "${args[@]}"
            "$py" -B cross_sample.py crossGuard crossGuard "${args[@]}"
        fi
    done
done
for seed in 1 11 17 23; do
    arms=(v7)
    if [[ $seed != 1 ]]; then
        "$py" -B cross_flow.py crossFlow --seed "$seed"
        arms=(start continuation position derivative interior)
    fi
    "$py" -B cross_flow_eval.py crossTracks crossFlow --seed "$seed"
    "$py" -B cross_boundary.py crossBoundary crossFlow --seed "$seed"
    for arm in "${arms[@]}"; do
        "$py" -B cross_flow_eval.py crossDraws crossFlow --seed "$seed" --sample "$arm"
    done
done
"$py" -B cross_report.py
"$py" -B plot_cross_decoders.py
