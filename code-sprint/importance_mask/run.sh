#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON_BIN:-../yam-venv/bin/python}
arch=$1
seed=$2
[[ "$arch" =~ ^(stencil|rotary)$ && "$seed" =~ ^(17|83)$ ]]
out=importance_mask/runs/$arch-$seed
mkdir -p "$out"
exec 9>"$out/.run.lock"
flock -n 9 || exit 0
"$py" -B architecture/train.py --train importance_mask/cache/train.jsonl \
    --vocab-train broad_edit/cache/train.jsonl --val broad_edit/cache/val.jsonl \
    --out "$out" --model "$arch" --width 112 --steps 1800 --batch 24 \
    --threads 1 --seed "$seed" --val-every 300 --recover
