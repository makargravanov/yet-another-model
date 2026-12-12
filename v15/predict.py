"""Stream text, optionally tracing how many real memory reads occurred at each character."""

import argparse
import json
import sys
from pathlib import Path

import torch

from adaptive import MAX_READS, load

# isort: split
from generate import Session


class Reader(Session):
    def __init__(self, *args):
        super().__init__(*args)
        self.trace = []
        self.phase = "input"

    @torch.inference_mode()
    def consume(self, token):
        info = {}
        self.logits = self.model.scan(torch.tensor([[token]]), self.state, trace=info)[0, 0]
        self.trace.append(
            {"phase": self.phase, "char": self.alpha.chars[token], "reads": int(info["depth"].item())}
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("prompt")
    p.add_argument("--append", action="append", default=[])
    p.add_argument("--wait", action="store_true")
    p.add_argument("--trace", type=Path)
    options = p.add_mutually_exclusive_group()
    options.add_argument("--cap", choices=range(1, MAX_READS + 1), type=int)
    options.add_argument("--force", choices=range(1, MAX_READS + 1), type=int)
    p.add_argument("--length", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.0)
    args = p.parse_args()
    torch.set_num_threads(1)
    model, alpha = load(args.checkpoint)
    if args.cap and model.policy == "fixed":
        p.error("--cap applies to the adaptive controller only")
    model.limit = args.cap or MAX_READS
    model.force = args.force
    session = Reader(model, alpha) if args.trace else Session(model, alpha)
    for text in [args.prompt, *args.append]:
        session.feed(text)
    if args.wait:
        for part in sys.stdin:
            session.feed(part)
    if args.trace:
        session.phase = "output"
    out = session.generate(args.length, temp=args.temperature)
    if args.trace:
        info = {
            "model": args.checkpoint.name,
            "output": out,
            "cap": args.cap,
            "force": args.force,
            "reads": sum(t["reads"] for t in session.trace),
            "events": session.trace,
        }
        args.trace.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(out)


if __name__ == "__main__":
    main()
