#!/usr/bin/env bash
# Same words and program; only order of numbered instructions changes.
set -euo pipefail
kind=${1:?model}
seed=${2:-17}
out=${3:-order/runs/${kind}-${seed}}
py=${PYTHON_BIN:-../yam-venv/bin/python}
test ! -f "$out/config.json"
"$py" -B architecture/train.py --train order/cache/train-mix.jsonl --val order/cache/val-shuffled.jsonl \
    --model "$kind" --steps 1600 --seed "$seed" --width 96 --batch 24 --threads 1 --out "$out" --val-every 400
for style in ordered shuffled reverse; do
 "$py" -B reports/validate_snapshots.py --tasks "order/cache/val-$style.jsonl" --out "$out" "val-$style=$out/last.pt"
done
