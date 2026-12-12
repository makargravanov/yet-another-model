#!/usr/bin/env bash
# Wait for the source adapter's verified final receipt before training.
set -euo pipefail
py=${PYTHON_BIN:-../yam-venv/bin/python}
source_root=benchmark/cache/oci
deadline=$((SECONDS+2400))
until [[ -s "$source_root/READY" ]]; do
    (( SECONDS < deadline )) || exit 1
    sleep 12
done
read -r count checksum < "$source_root/READY"
[[ "$count" =~ ^[0-9]+$ && "$checksum" =~ ^[0-9a-f]{64}$ ]]
(( count >= 512 ))
printf '%s  %s\n' "$checksum" "$source_root/checked.jsonl" | sha256sum --check
[[ $(wc -l < "$source_root/checked.jsonl") -eq $count ]]
test ! -e broad_mix/cache/manifest.json
"$py" -B -m broad_mix.prepare --broad "$source_root/checked.jsonl"
"$py" -B natural_mix/prepare.py --natural broad_mix/cache/broad-train.jsonl \
    --fraction 0.70 --out broad_mix/cache/mixture
mkdir -p broad_mix/runs
pids=()
for kind in stencil rclock rotary; do
    bash broad_mix/run.sh "$kind" > "broad_mix/${kind}-primary-17.log" 2>&1 &
    pids+=("$!")
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit "$status"
