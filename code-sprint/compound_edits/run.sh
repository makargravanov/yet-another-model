#!/usr/bin/env bash
# Exact-width comparison on two jointly distinguishable source edits.
set -euo pipefail
py=${PYTHON_BIN:-../yam-venv/bin/python}
kind=${1:-stencil}
out=compound_edits/runs/${kind}-17
data=compound_edits/cache
mkdir -p "$out"
exec 9>"$out/.run.lock"
flock -n 9 || exit 0
"$py" -B architecture/train.py --train "$data/train.jsonl" --vocab-train broad_edit/cache/train.jsonl \
    --val "$data/literal.jsonl" --out "$out" --model "$kind" --steps 1200 \
    --width 112 --batch 24 --seed 17 --threads 1 --val-every 300 --recover
for condition in literal reversed semantic; do
    tasks="$data/$condition.jsonl"
    raw="$out/$condition-actions.jsonl"
    prog="$out/$condition-programs.jsonl"
    if [[ ! -s "$out/$condition.score.json" ]]; then
        "$py" -B architecture/generate.py --checkpoint "$out/last.pt" --input "$tasks" --output "$raw"
        "$py" -B -m compound_edits.decode --tasks "$tasks" --predictions "$raw" --out "$prog" \
            > "$out/$condition-compile.json"
        "$py" -B -m benchmark.evaluate "$tasks" "$prog" --out "$out/$condition.score.json" \
            --details "$out/$condition.details.jsonl"
    fi
done
