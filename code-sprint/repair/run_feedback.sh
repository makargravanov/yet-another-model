#!/usr/bin/env bash
# Simulated two-turn task: one first guess, one repair only if a public case fails.
set -euo pipefail
kind=${1:?model}
seed=${2:?seed}
width=${3:-96}
steps=${4:-1500}
out=${5:-repair/runs/feedback-${kind}-${seed}}
py=${PYTHON_BIN:-../yam-venv/bin/python}
if [[ -f "$out/config.json" || -f "$out/last.pt" ]]; then
    echo "Refusing to overwrite an existing run: $out" >&2
    exit 2
fi
train=${FEEDBACK_TRAIN:-repair/cache/train-feedback-mix.jsonl}
val=${FEEDBACK_VAL:-repair/cache/val-feedback-mix.jsonl}
"$py" -B architecture/train.py --train "$train" \
    --val "$val" --model "$kind" --steps "$steps" \
    --seed "$seed" --width "$width" --batch 24 --threads 1 --out "$out" --val-every 300
"$py" -B architecture/generate.py --checkpoint "$out/last.pt" --input benchmark/data/val.jsonl \
    --output "$out/first.jsonl"
"$py" -B repair/feedback.py benchmark/data/val.jsonl --predictions "$out/first.jsonl" --out "$out/second"
if [[ -s "$out/second/feedback.jsonl" ]]; then
    "$py" -B architecture/generate.py --checkpoint "$out/last.pt" --input "$out/second/feedback.jsonl" \
        --output "$out/second/changed.jsonl"
else
    : > "$out/second/changed.jsonl"
fi
cat "$out/second/changed.jsonl" "$out/second/unchanged.jsonl" > "$out/second/merged.jsonl"
"$py" -B -m benchmark.evaluate "$out/second/tasks-private.jsonl" "$out/first.jsonl" --out "$out/first-private.score.json"
"$py" -B -m benchmark.evaluate "$out/second/tasks-private.jsonl" "$out/second/merged.jsonl" --out "$out/second-private.score.json"
"$py" -B reports/paired.py "$out/second/tasks-private.jsonl" "$out/second/merged.jsonl" "$out/first.jsonl" \
    --out "$out/private-paired.json" > /dev/null
