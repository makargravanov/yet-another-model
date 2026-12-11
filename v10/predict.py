"""One text request, optionally followed by a late question."""

import argparse
import sys
from pathlib import Path

import torch

from run import load


@torch.inference_mode()
def predict(model, codec, first, late=None, wait=False, limit=40):
    if not first.strip():
        raise ValueError("Empty prompt")
    text = torch.tensor([codec.encode(first)])
    if late is None and not wait:
        memory, mask = model.encode(text)
    else:
        if model.kind != "dense":
            state = model.observe(text)[2]
            # No text or old token features cross the boundary.
            del text, first
        if wait:
            print("Введите вопрос", file=sys.stderr, flush=True)
            late = input()
        event = torch.tensor([[codec.SEP] + codec.encode(late)])
        if model.kind != "dense":
            memory, mask, _ = model.observe(event, state)
        else:
            memory, mask = model.encode(text, event)
    ids = model.generate(memory, mask, limit)
    return codec.decode(ids[0].tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("text", help="prompt or source code")
    follow = p.add_mutually_exclusive_group()
    follow.add_argument("--late")
    follow.add_argument("--wait", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    model, codec = load(args.checkpoint)
    print(predict(model, codec, args.text, args.late, args.wait))
