#!/usr/bin/env bash
# The expanded pool gets approximately the same average repeat count per
# natural training task as the smaller-pool 1,800-update control.
set -euo pipefail
export MIX_CACHE=broad_mix/cache/extended-pair/expanded
width=128
seed=17
steps=4500
kinds=(stencil rotary)
deadline=$((SECONDS+5400))
for kind in "${kinds[@]}"; do
    baseline=broad_mix/runs/${kind}-corpus-expanded-w${width}-${seed}
    until [[ -s "$baseline/synthetic-val.score.json" ]]; do
        (( SECONDS < deadline )) || exit 1
        sleep 8
    done
done
pids=()
for kind in "${kinds[@]}"; do
    out=broad_mix/runs/${kind}-corpus-coverage-w${width}-${seed}
    bash broad_mix/run.sh "$kind" "$seed" "$steps" "$width" "$out" > "${out}.log" 2>&1 &
    pids+=("$!")
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit "$status"
