#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON_BIN:-../yam-venv/bin/python}
arch=$1
fmt=$2
seed=$3
[[ "$arch" =~ ^(stencil|rotary)$ && "$fmt" =~ ^(python|dsl)$ && "$seed" =~ ^(17|83)$ ]]
out=pipeline_dsl/runs/$arch-$fmt-$seed
mkdir -p "$out"
exec 9>"$out/.run.lock"
flock -n 9 || exit 0
if [[ "$fmt" == dsl ]]; then
    train=pipeline_dsl/cache/dsl-train.jsonl
    val=pipeline_dsl/cache/dsl-val.jsonl
else
    train=benchmark/data/train.jsonl
    val=benchmark/data/val.jsonl
fi
"$py" -B architecture/train.py --train "$train" --val "$val" \
    --vocab-train pipeline_dsl/cache/vocab.jsonl --out "$out" --model "$arch" \
    --width 128 --steps 1200 --batch 24 --threads 1 --seed "$seed" \
    --symbols 8 --val-every 300 --recover
