#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON_BIN:-../yam-venv/bin/python}
kind=${1:?model}
seed=${2:?seed}
[[ "$kind" =~ ^(dual|dual-recursive|rotary|stencil)$ && "$seed" =~ ^(17|83)$ ]]
out=recursive_controller/runs/$kind-$seed
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || exit 0
"$py" -B architecture/train.py --train broad_mix/cache/mixture/mixed.jsonl \
    --vocab-train broad_mix/cache/mixture/vocab.jsonl --val broad_mix/cache/broad-val.jsonl \
    --model "$kind" --steps 600 --seed "$seed" --width 128 --batch 24 \
    --threads 1 --out "$out" --symbols 8 --arg-slots 4 --val-every 300 --recover
for dev in broad mbpp synthetic; do
    case "$dev" in
      broad) tasks=broad_mix/cache/broad-val.jsonl;;
      mbpp) tasks=benchmark/cache/mbpp/val.jsonl;;
      synthetic) tasks=combined/cache/val.jsonl;;
    esac
    "$py" -B architecture/generate.py --checkpoint "$out/last.pt" --input "$tasks" --output "$out/$dev.jsonl"
    "$py" -B -m benchmark.evaluate "$tasks" "$out/$dev.jsonl" --out "$out/$dev.score.json"
done
