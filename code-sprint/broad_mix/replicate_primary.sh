#!/usr/bin/env bash
# Keep width-128 validation replicates independent of final observed ranks.
set -euo pipefail
py=${PYTHON_BIN:-../yam-venv/bin/python}
deadline=$((SECONDS+2400))
kinds=(stencil rclock rotary)
for kind in "${kinds[@]}"; do
    out=broad_mix/runs/${kind}-w128-17
    until [[ -s "$out/broad-val.score.json" && -s "$out/mbpp-val.score.json" ]]; do
        (( SECONDS < deadline )) || exit 1
        sleep 8
    done
done
# Let the two alpha jobs release their CPU budget before running this series.
for cond in control alpha; do
    out=broad_mix/runs/stencil-locals-${cond}-17
    until [[ -s "$out/synthetic-val.score.json" ]]; do
        (( SECONDS < deadline )) || exit 1
        sleep 8
    done
done
pids=()
for kind in stencil rclock; do
    bash broad_mix/run.sh "$kind" 83 1800 128 > "broad_mix/${kind}-replica-83.log" 2>&1 &
    pids+=("$!")
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
(( status==0 )) || exit "$status"
# Plain baseline uses a slot once the first two have finished.
exec bash broad_mix/run.sh rotary 83 1800 128 > broad_mix/rotary-replica-83.log 2>&1
