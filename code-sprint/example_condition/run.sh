#!/usr/bin/env bash
# Matched I/O-conditioned generation; never opens an official test file.
set -euo pipefail
py=${PYTHON_BIN:-../yam-venv/bin/python}
cfg=example_condition/cache
nat=$cfg/mixture
base=broad_mix/cache/extended-pair/expanded
kind=${1:-stencil}
out=example_condition/runs/${kind}-w128-17
mkdir -p "$out"
exec 9>"$out/.run.lock"
flock -n 9 || exit 0
test -s "$nat/manifest.json"
"$py" -B architecture/train.py --train "$nat/mixed.jsonl" --vocab-train "$base/vocab.jsonl" \
    --val "$cfg/broad-val.jsonl" --model "$kind" --steps 1800 --seed 17 --width 128 \
    --batch 24 --threads 1 --out "$out" --symbols 8 --arg-slots 4 --val-every 300 --recover
for dev in broad mbpp; do
    for cond in examples clean; do
        if [[ "$cond" == examples ]]; then tasks="$cfg/$dev-val.jsonl"; else tasks="$cfg/$dev-val-clean.jsonl"; fi
        tag="$dev-$cond"
        if [[ ! -s "$out/$tag.score.json" ]]; then
            "$py" -B reports/validate_snapshots.py --tasks "$tasks" --out "$out" "$tag=$out/last.pt"
        fi
    done
done
