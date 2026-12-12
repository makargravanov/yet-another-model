#!/usr/bin/env bash
# Learn a single COPY action instead of re-emitting a verified training solution.
set -euo pipefail
py=${PYTHON_BIN:-../yam-venv/bin/python}
kind=${1:-stencil}
width=${2:-128}
seed=${3:-17}
steps=${4:-1800}
copy=broad_mix/cache/copy-edit
hints=broad_mix/cache/retrieval
vocab=broad_mix/cache/extended-pair/expanded/vocab.jsonl
index=benchmark/cache/oci_extended/broad-filtered.jsonl
out=broad_mix/runs/${kind}-copy-edit-w${width}-${seed}
test ! -f "$out/config.json"
"$py" -B architecture/train.py --train "$copy/mixture/mixed.jsonl" --vocab-train "$vocab" \
    --val "$hints/broad-val.jsonl" --model "$kind" --steps "$steps" --seed "$seed" --width "$width" \
    --batch 24 --threads 1 --out "$out" --symbols 8 --arg-slots 4 --val-every 300
for dev in broad mbpp; do
    tasks="$hints/$dev-val.jsonl"
    raw="$out/$dev-raw.jsonl"
    decoded="$out/$dev-copy-edit-val.jsonl"
    "$py" -B architecture/generate.py --checkpoint "$out/last.pt" --input "$tasks" --output "$raw"
    "$py" -B -m broad_mix.copy_edit decode --index "$index" --tasks "$tasks" --predictions "$raw" \
      --out "$decoded" > "$out/$dev-decoding.json"
    "$py" -B -m benchmark.evaluate "$tasks" "$decoded" --out "$out/$dev-copy-edit-val.score.json" \
      --details "$out/$dev-copy-edit-val.details.jsonl"
done
