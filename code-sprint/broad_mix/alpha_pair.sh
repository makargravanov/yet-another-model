#!/usr/bin/env bash
# Paired training. Equal corpus/task IDs, model, vocabulary, seed and schedule.
set -euo pipefail
py=${PYTHON_BIN:-../yam-venv/bin/python}
kind=${1:-stencil}
seed=${2:-17}
steps=${3:-1800}
width=${4:-128}
root=broad_mix/cache/alpha-pair
test -s broad_mix/cache/alpha/train.jsonl
test ! -e "$root"
base=broad_mix/cache/broad-train.jsonl
alpha=broad_mix/cache/alpha/train.jsonl
"$py" -B - "$base" "$alpha" <<'PY'
import sys
from benchmark.evaluate import read_jsonl
left,right=[read_jsonl(p) for p in sys.argv[1:]]
if list(left)!=list(right) or not any(left[u]["code"]!=right[u]["code"] for u in left):
    raise ValueError("Expected matched IDs and an actual representation change.")
for u in left:
    if left[u]["split"] != "train" or right[u]["split"] != "train":
        raise ValueError("Alpha pair is train-only.")
    if any(left[u][k]!=right[u][k] for k in ("prompt","cases","entry_point")):
        raise ValueError(f"{u}: compiler changed prompt or behavior specification.")
PY
"$py" -B natural_mix/prepare.py --natural "$base" --fraction .70 --out "$root/control"
"$py" -B natural_mix/prepare.py --natural "$alpha" --fraction .70 --out "$root/alpha"
"$py" -B - "$root" "$alpha" <<'PY'
from pathlib import Path
import json
import sys
root,labels=map(Path,sys.argv[1:])
control=(root/"control/vocab.jsonl").read_text()
aug=[]
for line in labels.read_text().splitlines():
    row=json.loads(line)
    aug.append(dict(row,id="alpha-vocab/"+row["id"]))
shared=control+"".join(json.dumps(r,ensure_ascii=True)+"\n" for r in aug)
for part in ("control","alpha"):
    (root/part/"vocab.jsonl").write_text(shared)
PY
pids=()
for condition in control alpha; do
    out=broad_mix/runs/${kind}-locals-${condition}-${seed}
    MIX_CACHE="$root/$condition" bash broad_mix/run.sh "$kind" "$seed" "$steps" "$width" "$out" > "${out}.log" 2>&1 &
    pids+=("$!")
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit "$status"
