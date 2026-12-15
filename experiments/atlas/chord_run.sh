#!/usr/bin/env bash
# Requires sector_run.sh outputs. Keep the tags in a clean out/ namespace.
set -euo pipefail
py=${PYTHON:-python}
ks=${1:-../..}
penalties=(double local plane)
for d in 1 452001 452002; do
    "$py" -B chord_v7.py chordVSeven --data-seed "$d" --test-seed 451174
    "$py" -B chord_v7.py chordRef --source chordVSeven --data-seed "$d" --test-seed 451177
    for s in 11 17 23; do
        common=(--data-seed "$d" --seed "$s")
        for mode in diffusion clean; do
            args=("${common[@]}" --mode "$mode")
            tag=chordAudit
            if [[ $d != 1 ]]; then
                tag=chordTransfer
                "$py" -B chord_base.py chordFit "${args[@]}"
                "$py" -B chord_train.py chordFit "${args[@]}" --arms continue spatial residual "${penalties[@]}"
            else
                "$py" -B chord_train.py chordFit "${args[@]}" --arms "${penalties[@]}"
            fi
            if [[ $d == 1 && $mode == diffusion ]]; then
                "$py" -B chord_eval.py chordAudit chordFit "${args[@]}" --test-seed 451172 --arms difference residual "${penalties[@]}"
            fi
            "$py" -B chord_eval.py "$tag" chordFit "${args[@]}" --test-seed 451174
            "$py" -B chord_train.py chordFit "${args[@]}" --arms tail guard
            "$py" -B chord_eval.py chordTail chordFit "${args[@]}" --test-seed 451175 --arms difference residual plane tail guard
            "$py" -B chord_noise.py chordNoise chordFit "${args[@]}"
            "$py" -B chord_margin.py chordMargin chordFit "${args[@]}"
            audit=(chord_eval.py chordMarginAudit chordFit "${args[@]}" --arms difference residual axis quarter)
            "$py" -B "${audit[@]}" --test-seed 451177
            if [[ $d == 452002 && $s == 17 && $mode == diffusion ]]; then
                "$py" -B "${audit[@]}" --test-seed 451174
            fi
        done
        for arm in difference residual "${penalties[@]}"; do
            "$py" -B chord_draw.py chordGenerate chordFit "${common[@]}" --arm "$arm"
        done
        for arm in tail guard; do
            "$py" -B chord_draw.py chordExtra chordFit "${common[@]}" --arm "$arm"
        done
        for arm in axis quarter; do
            "$py" -B chord_draw.py chordMarginGen chordFit "${common[@]}" --arm "$arm"
        done
        "$py" -B chord_train.py chordFit "${common[@]}" --mode diffusion --arms aim coupled
        "$py" -B chord_eval.py chordAimAudit chordFit "${common[@]}" --mode diffusion --test-seed 451174 --arms difference aim coupled
        for arm in aim coupled; do
            "$py" -B chord_draw.py chordAimGen chordFit "${common[@]}" --arm "$arm"
        done
        "$py" -B chord_soft.py chordSoft chordFit "${common[@]}"
        for arm in linear quadratic; do
            "$py" -B chord_draw.py chordSoftGen chordFit "${common[@]}" --arm "$arm"
        done
        "$py" -B chord_draw.py chordTimedGen chordFit "${common[@]}" --arm timed
    done
done
for name in circle sphere torus mobius klein; do
    for s in 11 17 23 29; do
        "$py" -B chord_train.py chordSurface --surface "$name" --seed "$s" --arms "${penalties[@]}"
        "$py" -B join_surface.py chordMesh chordSurface "$name" --seed "$s" --arms "${penalties[@]}"
        "$py" -B chord_train.py chordAimSurface --surface "$name" --seed "$s" --arms aim coupled
        "$py" -B join_surface.py chordAimMesh chordAimSurface "$name" --seed "$s" --arms aim coupled
        if [[ $s != 29 ]]; then
            for arm in local plane; do
                "$py" -B join_sample.py chordDraw chordSurface "$name" --seed "$s" --arm "$arm" --recalibrate
            done
            for arm in aim coupled; do
                "$py" -B join_sample.py chordAimDraw chordAimSurface "$name" --seed "$s" --arm "$arm" --recalibrate
            done
        fi
    done
done
for s in 11 17 23; do
    for mode in diffusion clean; do
        "$py" -B sector_ks.py chordKS --data "$ks" --mode "$mode" --seed "$s" --arms "${penalties[@]}"
        "$py" -B sector_ks.py chordAimKS --data "$ks" --mode "$mode" --seed "$s" --arms aim coupled
    done
done
"$py" -B chord_screen.py chordScreenFit chordFit --data "$ks"
for test in 451174 451177; do
    "$py" -B chord_witness.py chordWitness chordFit --test-seed "$test"
done
"$py" -B chord_transfer_report.py
"$py" -B plot_chord_transfer.py
