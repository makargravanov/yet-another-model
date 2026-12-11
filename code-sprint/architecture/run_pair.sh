#!/usr/bin/env bash
# One-thread per run. Execute with bash architecture/run_pair.sh RUN_TAG KIND SEED [train flags ...]
# from the code-lab directory, or set PYTHON to the desired interpreter.
set -euo pipefail
py="${PYTHON:-python}"
tag="$1"
kind="$2"
seed="$3"
shift 3
run="architecture/runs/$tag-$kind-$seed"
mkdir -p architecture/runs
"$py" -B architecture/train.py --train benchmark/data/train.jsonl --val benchmark/data/val.jsonl \
    --out "$run" --model "$kind" --seed "$seed" --batch 24 --steps 1200 \
    --val-every 200 --log-every 50 --snapshots 200 400 800 "$@" >"$run.log" 2>&1
"$py" -B architecture/generate.py --checkpoint "$run/last.pt" --input benchmark/data/val.jsonl \
    --output "$run/val.jsonl" >>"$run.log" 2>&1
"$py" -B -m benchmark.evaluate benchmark/data/val.jsonl "$run/val.jsonl" \
    --out "$run/val-summary.json" --details "$run/val-scores.jsonl" >>"$run.log" 2>&1
