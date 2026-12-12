"""Generate from the exact same state that was used for the optional gate trace."""

import argparse
import json
import sys
from pathlib import Path

import torch

from memory import DeltaLM, load

# isort: split
from generate import Session


@torch.inference_mode()
def feed(session, text, trace=None):
    if trace is None:
        session.feed(text)
        return
    if not isinstance(session.model, DeltaLM):
        raise TypeError("Tracing is available for v14 only")
    for char in text:
        info = {}
        before = session.state.table
        ids = torch.tensor([session.alpha.encode(char)])
        session.logits = session.model.scan(ids, session.state, session.links, info)[0, 0]
        delta = session.state.table if before is None else session.state.table - before
        trace.append(
            {
                "char": char,
                "switch": round(info["switch"].item(), 5),
                "write_mean": round(info["write"].mean().item(), 5),
                "read": round(info["read"].item(), 5),
                "delta_norm": round(delta.norm().item(), 5),
            }
        )


def run():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("prompt")
    p.add_argument("--append", action="append", default=[])
    p.add_argument("--wait", action="store_true")
    p.add_argument("--no-read", action="store_true")
    p.add_argument("--trace", type=Path, help="write per-character memory diagnostics as JSON")
    p.add_argument("--length", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    torch.set_num_threads(1)
    session = Session(*load(args.checkpoint), links=not args.no_read)
    trace = [] if args.trace else None
    for part in [args.prompt, *args.append]:
        feed(session, part, trace)
    if args.wait:
        for part in sys.stdin:
            feed(session, part, trace)
    out = session.generate(args.length, args.temperature, args.seed)
    if trace is not None:
        record = {
            "model": args.checkpoint.name,
            "reads_enabled": session.links,
            "steps": trace,
            "output": out,
        }
        args.trace.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(out)


if __name__ == "__main__":
    run()
