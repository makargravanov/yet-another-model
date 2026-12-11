#!/usr/bin/env bash
# Run from code-sprint/. Training/selection use train and validation only.
set -euo pipefail
kind=${1:?model}
seed=${2:?seed}
width=${3:-128}
steps=${4:-1800}
out=${5:-combined/runs/${kind}-${seed}}
shift $(( $# > 5 ? 5 : $# ))
py=${PYTHON_BIN:-../yam-venv/bin/python}
if [[ -f "$out/config.json" || -f "$out/last.pt" ]]; then
    echo "Refusing to overwrite an existing run: $out" >&2
    exit 2
fi
"$py" -B architecture/train.py --train combined/cache/train.jsonl --val combined/cache/val.jsonl \
    --model "$kind" --steps "$steps" --seed "$seed" --width "$width" --batch 24 \
    --threads 1 --out "$out" --val-every 300 --snapshots 600 1200 "$@"
"$py" -B reports/validate_snapshots.py --tasks combined/cache/val.jsonl --out "$out" "val=$out/last.pt"
