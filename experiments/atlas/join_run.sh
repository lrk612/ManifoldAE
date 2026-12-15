#!/usr/bin/env bash
# Run after ability_run.sh. The argument points at KS data and the seed 1 v7 weights.
set -euo pipefail
py=${PYTHON:-python}
data=${1:-../..}
train() { "$py" -B join_train.py "$1" "$2" --seed "$3" --arm "$4"; }
sample() {
    local tag=$1 src=$2 name=$3 seed=$4 arm=$5
    shift 5
    "$py" -B join_sample.py "$tag" "$src" "$name" --seed "$seed" --arm "$arm" "$@"
}
for seed in 11 17 23; do
    arms=(dual secant transfer joint anchor anchored)
    for arm in "${arms[@]}"; do
        train joinLorenz lorenz "$seed" "$arm"
        sample joinDraws joinLorenz lorenz "$seed" "$arm"
    done
    "$py" -B join_flow.py joinTracks joinLorenz --seed "$seed" --arms start "${arms[@]}"
    for arm in start "${arms[@]}"; do
        sample joinCal joinLorenz lorenz "$seed" "$arm" --recalibrate
    done
    for arm in common difference; do
        train joinSplit lorenz "$seed" "$arm"
        sample joinPartDraws joinSplit lorenz "$seed" "$arm"
        sample joinPartCal joinSplit lorenz "$seed" "$arm" --recalibrate
    done
    "$py" -B join_flow.py joinPartFlow joinSplit --seed "$seed" --arms common difference
    "$py" -B join_collision.py joinContacts --mode lorenz --seed "$seed"
    "$py" -B join_clean.py joinClean --seed "$seed"
    "$py" -B join_clean.py joinClean --seed "$seed" --eval
    "$py" -B join_collision.py joinContacts --mode lorenz_clean --seed "$seed"
done
for seed in 11 17 23 29; do
    arms=(dual secant joint)
    if [[ $seed != 29 ]]; then arms+=(anchored); fi
    for name in circle sphere torus mobius klein; do
        for arm in "${arms[@]}"; do
            train joinAtlas "$name" "$seed" "$arm"
            if [[ $seed != 29 ]]; then sample joinDraws joinAtlas "$name" "$seed" "$arm"; fi
        done
        "$py" -B join_surface.py joinGeometry joinAtlas "$name" --seed "$seed" --arms start "${arms[@]}"
        train joinDiff "$name" "$seed" difference
        "$py" -B join_surface.py joinDiffEval joinDiff "$name" --seed "$seed" --arms difference
        if [[ $seed != 29 ]]; then
            sample joinDiffDraw joinDiff "$name" "$seed" difference
            sample joinDiffCal joinDiff "$name" "$seed" difference --recalibrate
        fi
    done
done
"$py" -B join_ks_eval.py joinKSTest joinKS --seed 1 --data "$data" --mode v7
"$py" -B join_collision.py joinContacts --seed 1 --data "$data" --mode v7
for seed in 11 17 23; do
    for mode in diffusion clean; do
        args=(--seed "$seed" --mode "$mode" --data "$data")
        "$py" -B join_ks.py joinKS "${args[@]}"
        "$py" -B join_ks_eval.py joinKSTest joinKS "${args[@]}"
        "$py" -B join_collision.py joinContacts "${args[@]}"
        "$py" -B join_ks.py joinKSExtra --difference-from joinKS "${args[@]}"
        "$py" -B join_ks_eval.py joinKSExtra joinKS --extra joinKSExtra "${args[@]}"
        "$py" -B join_collision.py joinKSExtra --extra joinKSExtra "${args[@]}"
    done
done
"$py" -B join_witness.py joinWitness
"$py" -B join_report.py
"$py" -B plot_join.py
