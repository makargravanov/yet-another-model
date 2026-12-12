#!/usr/bin/env bash
# Match width/seed/base lexicon, vary only the request wording in training.
set -euo pipefail
py=${PYTHON_BIN:-../yam-venv/bin/python}
kind=${1:-stencil}
seed=${2:-17}
[[ "$seed" =~ ^(17|83)$ ]]
out=broad_edit_action/runs/${kind}-semantic-mix-${seed}
root=broad_edit_action/cache/semantic-mix
baseline=broad_edit_action/runs/${kind}-${seed}
mkdir -p "$out"
exec 9>"$out/.run.lock"
flock -n 9 || exit 0
for variant in original mixed; do
    if [[ "$variant" == mixed ]]; then
        "$py" -B architecture/train.py --train "$root/train.jsonl" --vocab-train broad_edit/cache/train.jsonl \
            --val broad_edit/cache/val.jsonl --out "$out" --model "$kind" --steps 1800 \
            --batch 24 --threads 1 --width 112 --seed "$seed" --val-every 300 --recover
        model="$out/last.pt"
    else
        model="$baseline/last.pt"
    fi
    for fold in novel semantic val; do
        case "$fold" in
            novel) tasks="$root/novel.jsonl";;
            semantic) tasks=broad_edit_action/cache/semantic.jsonl;;
            val) tasks=broad_edit/cache/val.jsonl;;
        esac
        tag="$variant-$fold"
        if [[ ! -s "$out/$tag.score.json" ]]; then
            "$py" -B architecture/generate.py --checkpoint "$model" --input "$tasks" --output "$out/$tag-actions.jsonl"
            "$py" -B -m broad_edit_action.actions apply --tasks "$tasks" --results "$out/$tag-actions.jsonl" \
                --out "$out/$tag-programs.jsonl" > "$out/$tag-applied.json"
            "$py" -B -m benchmark.evaluate "$tasks" "$out/$tag-programs.jsonl" --out "$out/$tag.score.json" \
                --details "$out/$tag.details.jsonl"
        fi
    done
done
