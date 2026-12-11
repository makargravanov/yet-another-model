"""One text translation, late questions, or an interactive append-only session."""

import argparse
import json
import sys
from pathlib import Path

import torch

from temporal import load


@torch.inference_mode()
def run(args):
    model, codec = load(args.checkpoint)
    if not args.wait and not args.ask:
        text = torch.tensor([codec.encode(args.source)])
        print(codec.decode(model.generate(*model.encode(text))[0].tolist()))
        return
    state = model.store([args.source])
    if args.wait:
        print(
            "Введите вопрос. Для новой строки кода используйте + код. Пустая строка завершает сеанс.",
            file=sys.stderr,
            flush=True,
        )
    for line in sys.stdin if args.wait else args.ask:
        line = line.strip()
        if not line:
            break
        if args.wait and line.startswith("+ "):
            state = model.append(state, [line[2:]])
            print(json.dumps({"lines": state.stops.size(1)}), flush=True)
            continue
        ids, steps, halted = model.ask(state, [line], budget=args.budget)
        result = {
            "question": line,
            "output": codec.decode(ids[0].tolist()) if halted.item() else None,
            "reads": steps.item(),
            "halted": halted.item(),
        }
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("source")
    p.add_argument("--budget", type=int, default=24)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--wait", action="store_true")
    g.add_argument("--ask", "--late", action="append")
    torch.set_num_threads(1)
    run(p.parse_args())
