#!/usr/bin/env bash
# Measure added training diversity under the original, untouched development set.
set -euo pipefail
py=${PYTHON_BIN:-../yam-venv/bin/python}
kind=${1:-stencil}
width=${2:-128}
seed=${3:-17}
steps=${4:-1800}
src=benchmark/cache/oci_extended
root=broad_mix/cache/extended-pair
test -s "$src/READY"
read -r count checksum < "$src/READY"
[[ "$count" =~ ^[0-9]+$ && "$checksum" =~ ^[0-9a-f]{64}$ ]]
(( count >= 1500 ))
printf '%s  %s\n' "$checksum" "$src/broad-filtered.jsonl" | sha256sum --check
[[ $(wc -l < "$src/broad-filtered.jsonl") -eq $count ]]
if [[ ! -s "$root/READY" ]]; then
    "$py" -B - "$src" <<'PY'
from pathlib import Path
import sys
from benchmark.evaluate import read_jsonl
from benchmark.oci_extend import Holdout
p=Path(sys.argv[1])
orig=p/"original-filtered.jsonl"
new=p/"broad-filtered.jsonl"
if not new.read_bytes().startswith(orig.read_bytes()):
    raise ValueError("Both pools must include the same original vetted prefix.")
a,b,dev=map(read_jsonl,(orig,new,"broad_mix/cache/broad-val.jsonl"))
sealed=Holdout(dev.values())
if ((a.keys() - b.keys()) or (b.keys() & dev.keys())
    or any(sealed.collisions(d) or d["split"]!="train" for d in b.values())):
    raise ValueError("Group/ID leakage or non-train row in the extended pool.")
PY
    "$py" -B natural_mix/prepare.py --natural "$src/original-filtered.jsonl" --fraction .70 --out "$root/control"
    "$py" -B natural_mix/prepare.py --natural "$src/broad-filtered.jsonl" --fraction .70 --out "$root/expanded"
    # Same train-only vocabulary including spelling support for both pools.
    cp "$root/expanded/vocab.jsonl" "$root/control/vocab.jsonl"
    printf '%s\n' "$checksum" > "$root/READY"
fi
[[ $(cat "$root/READY") == "$checksum" ]]
pids=()
for condition in control expanded; do
    out=broad_mix/runs/${kind}-corpus-${condition}-w${width}-${seed}
    MIX_CACHE="$root/$condition" bash broad_mix/run.sh "$kind" "$seed" "$steps" "$width" "$out" > "${out}.log" 2>&1 &
    pids+=("$!")
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit "$status"
