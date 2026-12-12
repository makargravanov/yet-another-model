#!/usr/bin/env bash
# Rescore all methods against the identical, disjoint private probes in this pilot.
set -euo pipefail
py=${PYTHON_BIN:-../yam-venv/bin/python}
cfg=example_condition/cache
kind=${1:?model}
out=example_condition/runs/${kind}-w128-17
base=broad_mix/runs/${kind}-corpus-expanded-w128-17
for dev in broad mbpp; do
    tasks="$cfg/$dev-clean-disjoint.jsonl"
    "$py" -B -m benchmark.evaluate "$tasks" "$base/$dev-val.jsonl" --out "$out/$dev-baseline-private.score.json"
    for cond in examples clean; do
        pred="$out/$dev-$cond.jsonl"
        "$py" -B -m benchmark.evaluate "$tasks" "$pred" --out "$out/$dev-$cond-private.score.json"
    done
done
