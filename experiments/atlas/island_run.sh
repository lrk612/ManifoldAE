#!/usr/bin/env bash
# Run after chord_run.sh and the originP1 pretraining jobs, from experiments/atlas.
set -euo pipefail
py=${PYTHON:-python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg

for d in 1 452001 452002; do
    "$py" -B island_stress.py islandStress --name lorenz --data-seed "$d"
    "$py" -B island_scan.py islandScan --data-seed "$d"
    "$py" -B chord_v7.py islandRef --source chordVSeven --data-seed "$d" --test-seed 451178
    for s in 11 17 23; do
        for m in diffusion clean; do
            args=(--data-seed "$d" --seed "$s" --mode "$m")
            "$py" -B island_fit.py islandFit "${args[@]}"
            "$py" -B island_draw.py islandRec "${args[@]}"
            if [[ $m == diffusion ]]; then
                "$py" -B island_draw.py islandGen "${args[@]}" --generate
            fi
            for test in 451177 451178; do
                "$py" -B island_eval.py islandAudit "${args[@]}" --test-seed "$test"
            done
        done
    done
    for test in 451177 451178; do
        "$py" -B island_follow.py islandFollow --data-seed "$d" --test-seed "$test"
    done
done

for name in klein torus sphere mobius; do
    "$py" -B island_stress.py islandStress --name "$name"
    for s in 11 17 23; do
        for m in diffusion clean; do
            args=(--dataset "$name" --seed "$s" --mode "$m")
            "$py" -B island_surface.py islandSurface "${args[@]}" --stage train
            "$py" -B island_surface.py islandSurface "${args[@]}" --stage audit
            "$py" -B island_roots.py islandSurface "${args[@]}"
            "$py" -B island_surface_draw.py islandSurface "${args[@]}"
            for stage in train audit roots reconstruction; do
                "$py" -B island_transfer.py islandTransfer "${args[@]}" --stage "$stage"
            done
            if [[ $m == diffusion ]]; then
                "$py" -B island_surface_draw.py islandSurface "${args[@]}" --generate
                "$py" -B island_transfer.py islandTransfer "${args[@]}" --stage generate
                "$py" -B island_restart.py islandRestart --name "$name" --seed "$s"
                "$py" -B island_restart.py islandRestart --name "$name" --seed "$s" --geometry
                if [[ $name == klein || $name == torus ]]; then
                    "$py" -B island_cycle.py islandCycle --name "$name" --seed "$s"
                fi
            fi
        done
    done
done
for arm in difference quarter island restart; do
    "$py" -B island_trace.py islandTrace --arm "$arm"
done
"$py" -B island_report.py
"$py" -B plot_island.py
