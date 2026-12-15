#!/usr/bin/env bash
# Run from experiments/atlas. Assign a GPU to each independent invocation externally.
set -euo pipefail
: "${1:?system}" "${2:?training seed or v7}"
name=$1
seed=$2
py=${PYTHON:-python}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "$name" in circle|sphere|torus|mobius|klein) ;; *) exit 2 ;; esac
case "$seed" in 11|17|23|29|v7) ;; *) exit 2 ;; esac
if [[ $seed == v7 ]]; then
    "$py" -B origin_sample.py originGen originP1 originP2 "$name" --seed 1 --v7 "${3:?path to v7 log}"
    exit
fi
args=("$name" --seed "$seed" --data-seed 1)
tag=originP
resp=originD
audit=originAudit
delta=originDelta
normal=originDelta
noisy=originNoise
probes=(transfer reset unaligned)
if [[ $seed == 29 ]]; then
    args=("$name" --seed 29 --data-seed 31)
    tag=originH
    resp=originHD
    audit=originHA
    delta=originHDA
    normal=originHeld
    noisy=originHeld
    probes=(transfer)
fi
for arm in clean diffusion; do
    "$py" -B origin_fit.py "${tag}1" "$arm" "${args[@]}"
    "$py" -B origin_charts.py "${tag}2" "${tag}1" "$arm" "${args[@]}" --probes "${probes[@]}"
    "$py" -B origin_eval.py "$audit" "${tag}1" "${tag}2" "$arm" "${args[@]}" --probes "${probes[@]}"
    "$py" -B origin_distill.py "${resp}1" "${tag}1" "$arm" "${args[@]}"
    "$py" -B origin_charts.py "${resp}2" "${resp}1" "$arm" "${args[@]}" --probes transfer
    "$py" -B origin_eval.py "$delta" "${resp}1" "${resp}2" "$arm" "${args[@]}" --probes transfer
    "$py" -B origin_probe.py "$normal" "$arm" "${args[@]}" --sources "${tag}2" "${resp}2"
    "$py" -B origin_noise.py "$noisy" "$arm" "${args[@]}" --sources "${tag}2" "${resp}2"
done
"$py" -B origin_align.py originAlign "$name" --seed "$seed"
"$py" -B origin_align.py originClean "$name" --seed "$seed" --mode clean
if [[ $name:$seed == torus:17 || $name:$seed == klein:23 ]]; then
    "$py" -B origin_witness.py originWitness "$name" --seed "$seed"
fi
if [[ $seed == 29 ]]; then
    "$py" -B origin_graph.py originGraph "$name"
    if grep -q "^$name,31,120," "out/originGraph/${name}_31.csv"; then
        for arm in clean diffusion; do
            for source in original distilled; do
                "$py" -B origin_graph.py originGraphFit "$name" --fit "$arm" "$source"
            done
        done
    fi
fi
if [[ $seed != 29 ]]; then
    "$py" -B origin_trace.py originTrace "$name" --seed "$seed"
    "$py" -B origin_sample.py originGen originP1 originP2 "$name" --seed "$seed"
    "$py" -B origin_sample.py originDGen originD1 originD2 "$name" --seed "$seed"
    "$py" -B origin_switch.py originSwitch "$name" --seed "$seed"
    "$py" -B origin_switch.py originStrong "$name" --seed "$seed" --aligned originAlign
fi
