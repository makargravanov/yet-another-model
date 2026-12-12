#!/usr/bin/env bash
# Exact-capacity hypothesis test: reversible names from a public signature.
set -euo pipefail
seed=${1:-17}
steps=${2:-1800}
kind=${3:-rclock}
for x in active dummy; do
    dest=natural_mix/runs/${kind}-args-${x}-${seed}
    bash natural_mix/run.sh "$kind" mixed "$seed" 96 "$steps" "$dest" "$x" > "${dest}.log" 2>&1 &
    if [[ $x == active ]]; then first=$!; else second=$!; fi
done
status=0
wait "$first" || status=1
wait "$second" || status=1
exit "$status"
