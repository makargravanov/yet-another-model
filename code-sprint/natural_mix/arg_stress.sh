#!/usr/bin/env bash
# Secondary comparison on fixed development inputs, not public test sets.
set -euo pipefail
seed=${1:-17}
kind=${2:-rclock}
py=${PYTHON_BIN:-../yam-venv/bin/python}
for split in synthetic mbpp; do
    if [[ $split == synthetic ]]; then src=combined/cache/val.jsonl; else src=benchmark/cache/mbpp/val.jsonl; fi
    input=natural_mix/cache/rename-${split}-val.jsonl
    "$py" -B -m natural_mix.rename_challenge "$src" "$input"
    for condition in active dummy; do
        run=natural_mix/runs/${kind}-args-${condition}-${seed}
        pred="$run/rename-${split}.jsonl"
        "$py" -B architecture/generate.py --checkpoint "$run/last.pt" --input "$input" --output "$pred"
        "$py" -B -m natural_mix.rename_challenge "$input" "$run/rename-${split}.json" --predictions "$pred"
    done
done
