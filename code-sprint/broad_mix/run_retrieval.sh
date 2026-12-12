#!/usr/bin/env bash
# Positive conditioning uses the exact same train targets and vocabulary as the no-context control.
set -euo pipefail
py=${PYTHON_BIN:-../yam-venv/bin/python}
kind=${1:-stencil}
width=${2:-128}
seed=${3:-17}
steps=${4:-1800}
retr=broad_mix/cache/retrieval
alt=$retr/mixture
base=broad_mix/cache/extended-pair/expanded
out=broad_mix/runs/${kind}-retrieval-w${width}-${seed}
test ! -f "$out/config.json"
"$py" -B - "$retr/train.jsonl" benchmark/cache/oci_extended/broad-filtered.jsonl <<'PY'
import sys
from benchmark.evaluate import read_jsonl
left,right=[read_jsonl(p) for p in sys.argv[1:]]
if list(left)!=list(right):
    raise ValueError("Same train targets, IDs and ordering are required.")
for k in left:
    if (left[k]["split"] != "train" or right[k]["split"] != "train"
       or not left[k]["prompt"].startswith(right[k]["prompt"])
       or any(left[k][v]!=right[k][v] for v in ("code","entry_point","cases"))):
        raise ValueError(f"{k}: context comparison changed the task.")
PY
if [[ ! -s "$alt/manifest.json" ]]; then
    "$py" -B natural_mix/prepare.py --natural "$retr/train.jsonl" --fraction .70 --out "$alt"
fi
"$py" -B architecture/train.py --train "$alt/mixed.jsonl" --vocab-train "$base/vocab.jsonl" \
    --val "$retr/broad-val.jsonl" --model "$kind" --steps "$steps" --seed "$seed" --width "$width" \
    --batch 24 --threads 1 --out "$out" --symbols 8 --arg-slots 4 --val-every 300
for dev in broad-retrieved mbpp-retrieved broad-clean mbpp-clean synthetic; do
    case "$dev" in
      broad-retrieved) tasks="$retr/broad-val.jsonl";;
      mbpp-retrieved) tasks="$retr/mbpp-val.jsonl";;
      broad-clean) tasks=broad_mix/cache/broad-val.jsonl;;
      mbpp-clean) tasks=benchmark/cache/mbpp/val.jsonl;;
      synthetic) tasks=combined/cache/val.jsonl;;
    esac
    "$py" -B reports/validate_snapshots.py --tasks "$tasks" --out "$out" "$dev-val=$out/last.pt"
done
