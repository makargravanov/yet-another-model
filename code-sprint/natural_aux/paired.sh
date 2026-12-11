#!/usr/bin/env bash
# Run from the experiment root; exactly one CPU thread per training worker.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="${PYTHON:-../yam-venv/bin/python}"
arm="$1"
case "$arm" in
  control) train=combined/cache/train.jsonl ;;
  independent) train=natural_aux/cache/mixed-independent.jsonl ;;
  *) echo 'Expected control or independent.' >&2; exit 2 ;;
esac
out="natural_aux/runs/$arm"
mkdir -p "$out"
sha256sum architecture/{train,models,common,lex,perturb,generate}.py > "$out/architecture.sha256"
"$PY" -B architecture/train.py \
    --model rclock --width 96 --symbols 8 --seed 17 --batch 24 --steps 1500 \
    --threads 1 --val-every 500 --log-every 100 \
    --train "$train" --val combined/cache/val.jsonl \
    --vocab-train natural_aux/cache/vocab.jsonl --out "$out"
for split in combined natural; do
  data=combined/cache/val.jsonl
  if [[ "$split" == natural ]]; then data=natural_aux/cache/internal-val.jsonl; fi
  "$PY" -B architecture/generate.py --checkpoint "$out/last.pt" \
     --threads 1 --input "$data" --output "$out/$split.jsonl"
  "$PY" -B -m benchmark.evaluate "$data" "$out/$split.jsonl" \
     --out "$out/$split-summary.json" --details "$out/$split-details.jsonl"
done
