#!/usr/bin/env bash
# Matched tokenizer/optimizer budget, original versus paraphrase training.
set -euo pipefail
kind=${1:?model}
variant=${2:?plain or reshaped}
seed=${3:-17}
out=${4:-wording/runs/${kind}-${variant}-${seed}}
py=${PYTHON_BIN:-../yam-venv/bin/python}
aug=benchmark/cache/paraphrase/train.jsonl
case "$variant" in
  plain) train=benchmark/data/train.jsonl ;;
  reshaped) train=$aug ;;
  *) exit 2 ;;
esac
test ! -f "$out/config.json"
"$py" -B architecture/train.py --train "$train" --vocab-train "$aug" --val benchmark/data/val.jsonl \
    --model "$kind" --steps 1200 --seed "$seed" --width 96 --batch 24 --threads 1 --out "$out" --symbols 8 --val-every 300
"$py" -B reports/validate_snapshots.py --tasks benchmark/data/val.jsonl --out "$out" "original-val=$out/last.pt"
for form in original order familiar; do
  "$py" -B reports/validate_snapshots.py --tasks "benchmark/wording-data/cache/$form.jsonl" --out "$out" "wording-$form=$out/last.pt"
done
