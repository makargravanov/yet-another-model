#!/usr/bin/env bash
# One CPU worker at a time; original trainer and generation defaults except as noted.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON_BIN:-python}
data=broad_edit/cache
seed=${1:-17}
[[ "$seed" =~ ^(17|83)$ ]]
runs=broad_edit/runs
if [[ "$seed" != 17 ]]; then runs="$runs/seed-$seed"; fi
mkdir -p "$runs"
test -s "$data/manifest.json"
for kind in stencil rotary; do
    out="$runs/$kind"
    test ! -f "$out/config.json"
    "$py" -B architecture/train.py --train "$data/train.jsonl" --val "$data/val.jsonl" \
        --out "$out" --model "$kind" --steps 1800 --batch 24 --threads 1 --width 112 \
        --seed "$seed" --snapshots 600 1200 --val-every 300 > "$runs/$kind.log" 2>&1
done
