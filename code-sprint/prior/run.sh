#!/usr/bin/env bash
# From the lab root: PYTHON=/path/to/python bash prior/run.sh lexical|scalars|strong
# Each training invocation needs a fresh output directory.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py="${PYTHON:-python}"
base=benchmark/data/train.jsonl
val=benchmark/data/val.jsonl
extra=()
controls=()
models=(memory transformer)
steps=(200 400 800 1200)
case "${1:-}" in
    lexical)
        runs=prior/runs
        train="$base"
        modes=(random lexical shuffled)
        out=prior/validation.json
        ;;
    scalars)
        runs=prior/runs/scalars
        train=prior/data/scalars.jsonl
        modes=(random)
        out=prior/scalars.json
        extra=(--vocab-train "$base")
        "$py" -B -m prior.augment --train "$base" --out "$train"
        ;;
    strong)
        runs=prior/runs/strong
        train="$base"
        models=(clock rotary)
        modes=(random lexical)
        steps=(400 800 1200)
        out=prior/strong.json
        if [[ -n "${STRONG_CONTROLS:-}" ]]; then
            controls=(--controls "$STRONG_CONTROLS")
        fi
        ;;
    *)
        echo 'Usage: bash prior/run.sh lexical|scalars|strong' >&2
        exit 2
        ;;
esac
for seed in 17 83; do
    for model in "${models[@]}"; do
        for mode in "${modes[@]}"; do
            if [[ "$mode" == random && ${#controls[@]} -gt 0 ]]; then
                continue
            fi
            "$py" -B -m architecture.train --train "$train" --val "$val" \
                --model "$model" --init "$mode" --seed "$seed" --threads 1 \
                --steps 1200 --width 96 --batch 24 --val-every 200 --snapshots 200 400 800 \
                --out "$runs/pilot-$model-$mode-$seed" "${extra[@]}"
        done
    done
done
"$py" -B -m prior.report --runs "$runs" --modes "${modes[@]}" \
    --models "${models[@]}" --steps "${steps[@]}" "${controls[@]}" \
    --val "$val" --out "$out" --details "$runs/details"
