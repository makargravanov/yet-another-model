#!/usr/bin/env bash
# Equal learning-rate grid for a less fragile comparison; dev only.
set -euo pipefail
py=${PYTHON_BIN:-../yam-venv/bin/python}
mix=broad_mix/cache/extended-pair/expanded
for rate in 0.001 0.003; do
    pids=()
    for kind in stencil rotary; do
        out=broad_mix/runs/${kind}-lr-${rate}-w128-17
        [[ ! -f "$out/config.json" ]]
        (
            "$py" -B architecture/train.py --train "$mix/mixed.jsonl" --vocab-train "$mix/vocab.jsonl" \
                --val broad_mix/cache/broad-val.jsonl --model "$kind" --steps 1800 --seed 17 --width 128 \
                --batch 24 --threads 1 --out "$out" --symbols 8 --arg-slots 4 --val-every 300 --lr "$rate"
            for part in broad mbpp synthetic; do
                case "$part" in
                    broad) tasks=broad_mix/cache/broad-val.jsonl;;
                    mbpp) tasks=benchmark/cache/mbpp/val.jsonl;;
                    synthetic) tasks=combined/cache/val.jsonl;;
                esac
                "$py" -B reports/validate_snapshots.py --tasks "$tasks" --out "$out" "$part-val=$out/last.pt"
            done
        ) > "${out}.log" 2>&1 &
        pids+=("$!")
    done
    status=0
    for p in "${pids[@]}"; do wait "$p" || status=1; done
    (( status==0 )) || exit "$status"
done
