#!/usr/bin/env bash
# Compare public-signature completion with the already recorded free generation.
set -euo pipefail
out=${1:?existing run directory}
py=${PYTHON_BIN:-../yam-venv/bin/python}
deadline=$((SECONDS+1200))
until [[ -s "$out/broad-val.score.json" && -s "$out/mbpp-val.score.json" ]]; do
    (( SECONDS < deadline )) || exit 1
    sleep 6
done
"$py" -B -m broad_mix.prefix_completion --tasks broad_mix/cache/broad-val.jsonl \
    --run "$out" --out "$out/broad-prefix-val.score.json"
"$py" -B -m broad_mix.prefix_completion --tasks benchmark/cache/mbpp/val.jsonl \
    --run "$out" --out "$out/mbpp-prefix-val.score.json"
