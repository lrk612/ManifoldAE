#!/usr/bin/env bash
# 默认使用正式的 11 组。传入 --archive DIR 时读取全部 29 组预处理数据。
# 示例：bash experiments/charts/temporal/run.sh --archive /path/to/prepared
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
dir=experiments/charts/temporal
run() { "${PYTHON:-python}" -B -u "$@"; }

archive=false
for opt in "$@"; do
    if [[ "$opt" == --archive || "$opt" == --archive=* ]]; then archive=true; fi
done
if $archive; then
    systems=$(tail -n +2 "$dir/datasets.csv" | cut -d, -f1)
else
    systems=$(run -c 'from timeseries.data import GROUP; print(*GROUP)')
fi

for name in $systems; do
    extra=()
    case "$name" in etth1|etth2|ettm2) extra=(--warmup);; esac
    run "$dir/run.py" "$name" "${extra[@]}" "$@"
done
run "$dir/summary.py"
if $archive; then
    run "$dir/plot.py" --input "$dir/out/timeseries.csv"
fi
