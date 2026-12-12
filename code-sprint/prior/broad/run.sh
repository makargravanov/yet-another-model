#!/usr/bin/env bash
# Matched ablation: change only the initial tied token embeddings.
set -euo pipefail
mode=${1:-lexical}
case "$mode" in lexical|shuffled) ;; *) echo 'expected lexical or shuffled' >&2; exit 2 ;; esac

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=${PYTHON_BIN:-python}
mix=broad_mix/cache/mixture
base=broad_mix/runs/rclock-w128-17
out=prior/runs/broad/$mode
for name in broad-val mbpp-val synthetic-val; do test -s "$base/$name.score.json"; done
test ! -e "$out/config.json"
"$py" -B architecture/train.py --train "$mix/mixed.jsonl" --vocab-train "$mix/vocab.jsonl" \
    --val broad_mix/cache/broad-val.jsonl --model rclock --steps 1800 --seed 17 --width 128 \
    --batch 24 --threads 1 --out "$out" --symbols 8 --arg-slots 4 --val-every 300 --init "$mode"
"$py" -B reports/validate_snapshots.py --tasks broad_mix/cache/broad-val.jsonl \
    --out "$out" "broad-val=$out/last.pt"
"$py" -B reports/validate_snapshots.py --tasks benchmark/cache/mbpp/val.jsonl \
    --out "$out" "mbpp-val=$out/last.pt"
