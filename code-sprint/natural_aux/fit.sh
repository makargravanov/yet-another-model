#!/usr/bin/env bash
# Additional descriptive diagnostic, not validation: these 25 programs are the treatment rows.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="${PYTHON:-../yam-venv/bin/python}"
arm="$1"
case "$arm" in control|independent) ;; *) echo "Use control or independent" >&2; exit 2 ;; esac
out="natural_aux/runs/$arm"
data=natural_aux/cache/natural-train.jsonl
"$PY" -B architecture/generate.py --checkpoint "$out/last.pt" \
     --threads 1 --input "$data" --output "$out/fit.jsonl"
"$PY" -B -m benchmark.evaluate "$data" "$out/fit.jsonl" \
     --out "$out/fit-summary.json" --details "$out/fit-details.jsonl"
