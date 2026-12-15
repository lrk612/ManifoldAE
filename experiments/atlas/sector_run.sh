#!/usr/bin/env bash
# Start from join_run.sh. New outputs go in out/sector*.
set -euo pipefail
py=${PYTHON:-python}
data=${1:-../..}
pairs=(signed bound nearest frozen random edges)
domain=(plain hinge rim)
match=(signed bound edges plain rim)
for seed in 11 17 23; do
    for arm in "${pairs[@]}" "${domain[@]}"; do
        "$py" -B sector_train.py sectorPair lorenz --seed "$seed" --arm "$arm"
    done
    "$py" -B join_flow.py sectorFlow sectorPair --seed "$seed" --arms "${pairs[@]}" "${domain[@]}"
    "$py" -B sector_contact.py sectorContacts sectorPair --seed "$seed" --arms difference "${pairs[@]}" "${domain[@]}"
    "$py" -B sector_audit.py sectorAudit sectorPair --seed "$seed" --arms difference "${pairs[@]}" "${domain[@]}"
    for arm in "${match[@]}"; do
        "$py" -B sector_train.py sectorClean lorenz --clean --seed "$seed" --arm "$arm"
    done
    "$py" -B sector_clean.py sectorCheck sectorClean --seed "$seed" --arms "${match[@]}"
    "$py" -B sector_rescue.py sectorRescue sectorPair --seed "$seed" --arms "${match[@]}"
    "$py" -B sector_rescue.py sectorMatch sectorClean --clean --seed "$seed" --arms "${match[@]}"
    "$py" -B sector_audit.py sectorCleanAudit sectorClean --clean --seed "$seed" --arms difference "${match[@]}"
    for mode in diffusion clean; do
        "$py" -B sector_ks.py sectorKS --data "$data" --seed "$seed" --mode "$mode" --arms "${match[@]}"
    done
done
for name in circle sphere torus mobius klein; do
    for seed in 11 17 23 29; do
        for arm in "${domain[@]}"; do
            "$py" -B sector_train.py sectorPair "$name" --seed "$seed" --arm "$arm"
        done
        "$py" -B join_surface.py sectorSurface sectorPair "$name" --seed "$seed" --arms "${domain[@]}"
    done
done
for name in lorenz circle sphere torus mobius klein; do
    sampled=(plain rim)
    if [[ $name == lorenz ]]; then sampled=("${match[@]}" hinge); fi
    for arm in "${sampled[@]}"; do
        for seed in 11 17 23; do
            args=(sectorPair "$name" --seed "$seed" --arm "$arm")
            "$py" -B join_sample.py sectorDraw "${args[@]}"
            "$py" -B join_sample.py sectorCal "${args[@]}" --recalibrate
        done
    done
done
"$py" -B sector_split.py sectorSplit --screen "$data"
for seed in 11 17 23; do
    for arm in continue spatial residual; do
        "$py" -B sector_split.py sectorSplit --seed "$seed" --arm "$arm"
        args=(sectorSplit lorenz --seed "$seed" --arm "$arm" --split)
        "$py" -B join_sample.py sectorGen "${args[@]}"
        "$py" -B join_sample.py sectorFresh "${args[@]}" --recalibrate
    done
    "$py" -B sector_cross.py sectorCross --seed "$seed"
    for arm in continue spatial residual; do
        "$py" -B sector_split.py sectorPlain --clean --seed "$seed" --arm "$arm"
    done
    for evaluation in 0 451171 451172 451173; do
        args=(--seed "$seed")
        if [[ $evaluation != 0 ]]; then args+=(--test-seed "$evaluation"); fi
        "$py" -B sector_split_eval.py "sectorVerified/diffusion/test$evaluation" sectorSplit "${args[@]}"
        "$py" -B sector_split_eval.py "sectorVerified/clean/test$evaluation" sectorPlain --clean "${args[@]}"
    done
done
"$py" -B sector_witness.py sectorExample
"$py" -B sector_report.py
"$py" -B plot_sector.py
