#!/usr/bin/env bash
# Alternate tokenizer, otherwise exact material/model/steps of the primary run.
set -euo pipefail
kind=${1:-stencil}
seed=${2:-17}
steps=${3:-1800}
width=${4:-128}
py=${PYTHON_BIN:-../yam-venv/bin/python}
out=broad_mix/runs/${kind}-hybrid-w${width}-${seed}
test ! -f "$out/config.json"
"$py" -B architecture/train.py --train broad_mix/cache/mixture/mixed.jsonl \
    --vocab-train broad_mix/cache/mixture/vocab.jsonl \
    --val broad_mix/cache/broad-val.jsonl --model "$kind" --steps "$steps" --seed "$seed" --width "$width" \
    --batch 24 --threads 1 --out "$out" --symbols 8 --arg-slots 4 --val-every 300 --tokenizer hybrid
for dev in broad mbpp synthetic; do
    case "$dev" in
      broad) tasks=broad_mix/cache/broad-val.jsonl;;
      mbpp) tasks=benchmark/cache/mbpp/val.jsonl;;
      synthetic) tasks=combined/cache/val.jsonl;;
    esac
    "$py" -B reports/validate_snapshots.py --tasks "$tasks" --out "$out" "$dev-val=$out/last.pt"
done
