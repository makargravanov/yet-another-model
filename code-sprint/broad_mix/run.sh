#!/usr/bin/env bash
# Compare model families with identical source/target exposure and width budget.
set -euo pipefail
kind=${1:?kind}
seed=${2:-17}
steps=${3:-1800}
width=${4:-128}
py=${PYTHON_BIN:-../yam-venv/bin/python}
mix=${MIX_CACHE:-broad_mix/cache/mixture}
out=${5:-broad_mix/runs/${kind}-w${width}-${seed}}
test ! -f "$out/config.json"
"$py" -B architecture/train.py --train "$mix/mixed.jsonl" --vocab-train "$mix/vocab.jsonl" \
    --val broad_mix/cache/broad-val.jsonl --model "$kind" --steps "$steps" --seed "$seed" --width "$width" \
    --batch 24 --threads 1 --out "$out" --symbols 8 --arg-slots 4 --val-every 300
for dev in broad mbpp synthetic; do
    case "$dev" in
      broad) tasks=broad_mix/cache/broad-val.jsonl;;
      mbpp) tasks=benchmark/cache/mbpp/val.jsonl;;
      synthetic) tasks=combined/cache/val.jsonl;;
    esac
    "$py" -B reports/validate_snapshots.py --tasks "$tasks" --out "$out" "$dev-val=$out/last.pt"
done
