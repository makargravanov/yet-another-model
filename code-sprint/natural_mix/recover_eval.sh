#!/usr/bin/env bash
# Resume scoring existing fully-trained checkpoints without restarting training.
set -euo pipefail
out=${1:?existing run directory}
py=${PYTHON_BIN:-../yam-venv/bin/python}
deadline=$((SECONDS+1200))
until "$py" -B - "$out" <<'PY'
from pathlib import Path
import json
import sys
p=Path(sys.argv[1])
try:
    cfg=json.loads((p/"config.json").read_text())
    final=json.loads((p/"events.jsonl").read_text().splitlines()[-1])
except (OSError, ValueError, IndexError):
    sys.exit(1)
sys.exit(not (final.get("event")=="train" and final.get("step")==cfg["steps"]
              and (p/"last.pt").is_file()))
PY
do
    (( SECONDS < deadline )) || exit 1
    sleep 5
done
for dev in synthetic natural; do
    if [[ -s "$out/$dev-val.score.json" ]]; then continue; fi
    if [[ "$dev" == synthetic ]]; then tasks=combined/cache/val.jsonl; else tasks=benchmark/cache/mbpp/val.jsonl; fi
    "$py" -B reports/validate_snapshots.py --tasks "$tasks" --out "$out" "$dev-val=$out/last.pt"
done
