#!/usr/bin/env bash
# Exchange 320 supervised updates for tutorial continuation with fixed total updates.
set -euo pipefail
py=${PYTHON_BIN:-../yam-venv/bin/python}
kind=${1:-stencil}
width=${2:-128}
seed=${3:-17}
total=${4:-1800}
presteps=320
prose=broad_mix/cache/tutorial-prose.jsonl
"$py" -B - "$prose" <<'PY'
import json
from pathlib import Path
import sys
source=Path("corpus/cache/pretrain.jsonl")
rows=[r for s in source.read_text().splitlines() if (r:=json.loads(s))["kind"]=="prose"]
if not rows or any(r["license"]!="PSF-2.0" for r in rows):
    raise ValueError("Unexpected corpus or licence")
p=Path(sys.argv[1])
p.write_text("".join(json.dumps(r,ensure_ascii=True)+"\n" for r in rows))
PY
case_train() {
    local condition=$1
    local npre=$2
    local out=broad_mix/runs/${kind}-tutor-${condition}-w${width}-${seed}
    test ! -f "$out/config.json"
    "$py" -B architecture/train.py --train broad_mix/cache/mixture/mixed.jsonl \
      --vocab-train broad_mix/cache/mixture/vocab.jsonl --val broad_mix/cache/broad-val.jsonl \
      --pretrain "$prose" --presteps "$npre" --model "$kind" --steps "$((total-npre))" \
      --seed "$seed" --width "$width" --batch 24 --threads 1 --out "$out" --symbols 8 \
      --arg-slots 4 --val-every 300
    for dev in broad mbpp synthetic; do
      case "$dev" in
        broad) tasks=broad_mix/cache/broad-val.jsonl;;
        mbpp) tasks=benchmark/cache/mbpp/val.jsonl;;
        synthetic) tasks=combined/cache/val.jsonl;;
      esac
      "$py" -B reports/validate_snapshots.py --tasks "$tasks" --out "$out" "$dev-val=$out/last.pt"
    done
}
case_train supervised 0 > "broad_mix/${kind}-tutor-supervised-${seed}.log" 2>&1 &
first=$!
case_train tutorial "$presteps" > "broad_mix/${kind}-tutor-pretraining-${seed}.log" 2>&1 &
second=$!
status=0
wait "$first" || status=1
wait "$second" || status=1
exit "$status"
