#!/usr/bin/env bash
# Scale only after a measurable development signal, never based on test.
set -euo pipefail
py=${PYTHON_BIN:-../yam-venv/bin/python}
deadline=$((SECONDS+2400))
kinds=(stencil rclock rotary)
for kind in "${kinds[@]}"; do
    out=broad_mix/runs/${kind}-w128-17
    until [[ -s "$out/broad-val.score.json" && -s "$out/mbpp-val.score.json" && -s "$out/synthetic-val.score.json" ]]; do
        (( SECONDS < deadline )) || exit 1
        sleep 8
    done
done
"$py" -B - <<'PY'
import json
from pathlib import Path
roots=[Path("broad_mix/runs") / (k+"-w128-17") for k in ("stencil","rclock","rotary")]
def score_at(p):
    return json.loads(p.read_text())["passed"]
values=[(score_at(r/"broad-val.score.json"),score_at(r/"mbpp-val.score.json")) for r in roots]
approved=any(a>=8 or b>=1 for a,b in values)
print(dict(gate=approved, counts=values))
if not approved:
    raise SystemExit(10)
PY
pids=()
for kind in "${kinds[@]}"; do
    bash broad_mix/run.sh "$kind" 17 1800 224 > "broad_mix/${kind}-w224-17.log" 2>&1 &
    pids+=("$!")
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
exit "$status"
