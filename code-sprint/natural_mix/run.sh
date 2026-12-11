#!/usr/bin/env bash
# Compare same model/parameter budgets with the same train-only vocabulary.
set -euo pipefail
kind=${1:?model}
variant=${2:?control or mixed}
seed=${3:-17}
width=${4:-96}
steps=${5:-1800}
out=${6:-natural_mix/runs/${kind}-${variant}-${seed}}
py=${PYTHON_BIN:-../yam-venv/bin/python}
test ! -f "$out/config.json"
"$py" -B architecture/train.py --train "natural_mix/cache/$variant.jsonl" --vocab-train natural_mix/cache/vocab.jsonl \
    --val combined/cache/val.jsonl --model "$kind" --steps "$steps" --seed "$seed" --width "$width" \
    --batch 24 --threads 1 --out "$out" --symbols 8 --val-every 300
for dev in synthetic natural; do
 if [[ "$dev" == synthetic ]]; then tasks=combined/cache/val.jsonl; else tasks=benchmark/cache/mbpp/val.jsonl; fi
 "$py" -B reports/validate_snapshots.py --tasks "$tasks" --out "$out" "$dev-val=$out/last.pt"
done
