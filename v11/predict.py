"""One text request or independent questions to the same stored state."""

import argparse
import json
import sys
from pathlib import Path

import torch

from adaptive import load, texts


@torch.inference_mode()
def run(args):
    model, codec = load(args.checkpoint)
    if not args.ask and not args.wait:
        # Keep the original v10 lossless tokenizer for single-turn translation.
        x = torch.tensor([codec.encode(args.text)])
        print(codec.decode(model.generate(*model.encode(x))[0].tolist()))
        return
    state = model.store(texts(codec, [args.text]))
    if args.wait:
        print(
            "Код обработан. Введите вопрос или пустую строку для завершения.",
            file=sys.stderr,
            flush=True,
        )
    for question in sys.stdin if args.wait else args.ask:
        question = question.rstrip("\n")
        if not question.strip():
            break
        q = texts(codec, [question])
        memory, mask, stats = model.answer_state(q, state, budget=args.budget)
        output = codec.decode(model.generate(memory, mask)[0].tolist())
        print(
            json.dumps(
                {
                    "question": question,
                    "output": output,
                    "reads": int(stats["reads"][0]),
                    "halted": bool(stats["halted"][0]),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("text")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--ask", "--late", action="append")
    g.add_argument("--wait", action="store_true")
    p.add_argument("--budget", type=int, default=16)
    torch.set_num_threads(1)
    run(p.parse_args())
