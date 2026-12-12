#!/usr/bin/env bash
# Only run after committing the hashed recipes; never used for development.
set -euo pipefail
frozen=${1:?directory with the published, sealed recipes}
out=${2:?new local output path}
py=${PYTHON_BIN:-../yam-venv/bin/python}
mkdir -p "$out"
"$py" -B - "$frozen" <<'PY'
from pathlib import Path
import json
import sys
from broad_mix.freeze_mbpp import digest
p=Path(sys.argv[1])
s=json.loads((p/"selection.json").read_text())
for name,r in s["benchmarks"].items():
    if digest(p/(name+"-recipe.json"))!=r["recipe_sha256"]:
        raise ValueError(f"{name}: recipe altered after sealing")
if digest(p/"rank-recipe.json")!=s["rank_plan_sha256"]:
    raise ValueError("Reranking recipe altered after sealing")
PY
pids=()
for bucket in mbpp fresh; do
    "$py" -B reports/eval_frozen.py "$frozen/$bucket-recipe.json" --out "$out/$bucket" --jobs 2 \
       > "$out/$bucket.log" 2>&1 &
    pids+=("$!")
done
(
    test -s "$out/rerank.json" || "$py" -B -m broad_mix.final_rerank "$frozen/rank-recipe.json" --out "$out/rerank.json"
) > "$out/rerank.log" 2>&1 &
pids+=("$!")
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
((status==0)) || exit "$status"
"$py" -B -m broad_mix.fresh_contrasts --tasks fresh_eval/cache/tasks.jsonl \
    --tasks-sha 7dfe1a3650c5b05470ae19280f760878889ebf4b06716f6bc1260ebff29b1382 \
    --out "$out/fresh-contrasts.json" "$out"/fresh/*.details.jsonl
