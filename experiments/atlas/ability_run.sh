#!/usr/bin/env bash
# Run from experiments/atlas after cross_run.sh using the same training environment.
set -euo pipefail
py=${PYTHON:-python}
for seed in 11 17 23 29; do
    for name in circle sphere torus mobius klein lorenz; do
        if [[ "$name" == lorenz && "$seed" == 29 ]]; then continue; fi
        "$py" -B ability_fit.py abilityFit "$name" --seed "$seed"
        "$py" -B ability_fit.py abilityStrict "$name" --seed "$seed" --tolerance .01
        if [[ "$name" == lorenz ]]; then
            "$py" -B ability_flow.py abilityFlow --seed "$seed"
            "$py" -B ability_pair.py abilityPair --seed "$seed"
            "$py" -B ability_bridge.py abilityBridge --seed "$seed"
            "$py" -B ability_bridge.py abilityBridge --seed "$seed" --eval
            for arm in owner dual flex_owner flex_dual; do
                "$py" -B ability_bridge.py abilityBridge --seed "$seed" --sample "$arm"
            done
        else
            "$py" -B ability_width.py abilitySurface "$name" --seed "$seed"
            "$py" -B ability_surface.py --tag abilitySurface --name "$name" --seed "$seed"
        fi
        if [[ "$seed" != 29 ]]; then
            for root in abilityFit abilityStrict; do
                for arm in point set local; do
                    "$py" -B ability_sample.py --tag abilityDraw --root "$root" --arm "$arm" \
                        --name "$name" --seed "$seed"
                done
            done
        fi
    done
done
"$py" -B ability_report.py
"$py" -B plot_ability.py
