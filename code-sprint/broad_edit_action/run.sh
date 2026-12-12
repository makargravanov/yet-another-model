#!/usr/bin/env bash
# Same visible editing request; learn one scoped action rather than copying the function.
set -euo pipefail
py=${PYTHON_BIN:-../yam-venv/bin/python}
kind=${1:-stencil}
seed=${2:-17}
out=broad_edit_action/runs/${kind}-${seed}
mkdir -p "$out"
exec 9>"$out/.run.lock"
flock -n 9 || exit 0
"$py" -B architecture/train.py --train broad_edit_action/cache/train.jsonl \
    --vocab-train broad_edit/cache/train.jsonl --val broad_edit/cache/val.jsonl \
    --out "$out" --model "$kind" --steps 1800 --batch 24 --threads 1 --width 112 \
    --seed "$seed" --val-every 300 --recover
for condition in val paraphrase semantic; do
    if [[ "$condition" == semantic ]]; then tasks=broad_edit_action/cache/semantic.jsonl; else tasks=broad_edit/cache/$condition.jsonl; fi
    if [[ ! -s "$out/$condition.score.json" ]]; then
        raw="$out/$condition-actions.jsonl"
        programs="$out/$condition-programs.jsonl"
        "$py" -B architecture/generate.py --checkpoint "$out/last.pt" --input "$tasks" --output "$raw"
        "$py" -B -m broad_edit_action.actions apply --tasks "$tasks" --results "$raw" --out "$programs" \
            > "$out/$condition-applied.json"
        "$py" -B -m benchmark.evaluate "$tasks" "$programs" --out "$out/$condition.score.json" \
            --details "$out/$condition.details.jsonl"
    fi
done
