#!/usr/bin/env bash
set -euo pipefail
kind=${1:?model}
seed=${2:?seed}
out=${3:-patch/runs/${kind}-${seed}}
py=${PYTHON_BIN:-../yam-venv/bin/python}
test ! -f "$out/config.json"
"$py" -B architecture/train.py --train patch/cache/train.jsonl --val patch/cache/val.jsonl --model "$kind" \
    --steps 1500 --seed "$seed" --width 96 --batch 24 --threads 1 --out "$out" --symbols 8 --val-every 300
for form in original masked; do
    if [[ "$form" == original ]]; then tasks=patch/cache/val.jsonl; else tasks=patch/cache/masked-val.jsonl; fi
    "$py" -B architecture/generate.py --checkpoint "$out/last.pt" --input "$tasks" --output "$out/$form.jsonl"
    "$py" -B -m patch.score "$tasks" "$out/$form.jsonl" --out "$out/$form.score.json"
done
