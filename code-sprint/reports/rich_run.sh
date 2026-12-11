#!/usr/bin/env bash
# Run from the code-sprint directory. No held-out data used for selection.
set -euo pipefail
kind=${1:?model}
seed=${2:?seed}
width=${3:-96}
steps=${4:-1500}
out=${5:-rich-results/${kind}-${seed}}
py=${PYTHON_BIN:-../yam-venv/bin/python}
dataset=benchmark/rich/data
if [[ -f "$out/config.json" || -f "$out/last.pt" ]]; then
    echo "Refusing to overwrite an existing run: $out" >&2
    exit 2
fi
"$py" -B architecture/train.py --train "$dataset/train.jsonl" --val "$dataset/val.jsonl" \
    --model "$kind" --steps "$steps" --seed "$seed" --width "$width" --batch 24 \
    --threads 1 --out "$out" --val-every 250 --snapshots 500 1000
for step in 500 1000 "$steps"; do
    checkpoint="$out/step-$step.pt"
    if [[ "$step" == "$steps" ]]; then checkpoint="$out/last.pt"; fi
    if [[ -s "$checkpoint" ]]; then
        "$py" -B reports/validate_snapshots.py --tasks "$dataset/val.jsonl" --out "$out" "val-$step=$checkpoint"
    fi
done
