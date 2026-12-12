"""Incremental ingestion, silent working-memory updates and optional emission."""

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import torch

from workspace import BaseState, Stopper, Workspace, load, load_stopper


class Session:
    """One stream or a batch of equal-length streams. No history of input strings is kept."""

    def __init__(self, model, alpha):
        self.net = model
        self.alpha = alpha
        self.base = BaseState()
        self.workspace = None
        self.logits = None
        self.ready = False

    @torch.inference_mode()
    def fork(self):
        """Share the weights and copy only the stream state for another continuation."""
        other = Session(self.net, self.alpha)
        other.base = deepcopy(self.base)
        other.workspace = deepcopy(self.workspace)
        other.logits = None if self.logits is None else self.logits.clone()
        other.ready = self.ready
        return other

    @torch.inference_mode()
    def ingest(self, ids):
        self.logits = self.net.base.scan(ids, self.base)[:, -1]
        self.workspace = self.net.writer.ingest(self.net.emb, ids, self.workspace)
        self.ready = False

    def feed(self, text):
        if text:
            self.ingest(torch.tensor([self.alpha.encode(text)]))

    @torch.inference_mode()
    def think(self, n=1):
        if self.workspace is None:
            raise ValueError("Supply input before thinking")
        if n < 0:
            raise ValueError("Steps must be nonnegative")
        self.net.run(self.workspace, n)
        self.ready = self.ready or n > 0

    @torch.inference_mode()
    def settle(self, stopper, limit=10):
        """Run silent cycles only on live streams. Return (counts, reached_limit_without_stop)."""
        if self.workspace is None or limit < 1:
            raise ValueError("Need input and a positive budget")
        s = self.workspace
        live = torch.arange(len(s.work))
        counts = torch.zeros_like(live)
        gate = self.net.writer.route(s.hidden[0])[:, 3].sigmoid()
        for step in range(1, limit + 1):
            part = Workspace(
                s.symbols,
                s.edges[live],
                s.work[live],
                s.address[live],
                s.query[live],
                s.hidden[:, live],
                s.reader[live],
                s.cursor[live],
                s.codes,
                s.seen[live],
            )
            previous, prev_reader = part.work, part.reader
            self.net.writer.tick(part, self.net.commit)
            features = Stopper.features(part, previous, prev_reader, gate[live])
            done = stopper(features) >= 0
            s.work[live] = part.work
            s.reader[live] = part.reader
            # cursor and query can initially have the same storage.
            if step == 1:
                s.cursor = s.cursor.clone()
            s.cursor[live] = part.cursor
            counts[live] += 1
            live = live[~done]
            if live.numel() == 0:
                break
        self.ready = True
        exhausted = torch.zeros_like(counts, dtype=torch.bool)
        exhausted[live] = True
        return counts, exhausted

    @torch.inference_mode()
    def probabilities(self):
        if self.logits is None:
            raise ValueError("Supply input before reading")
        if not self.ready:
            return self.logits.log_softmax(-1)
        return self.net.writer.log_probs(self.net.emb, self.workspace, self.logits)

    @torch.inference_mode()
    def generate(self, length=2, steps=4, temperature=0.0, seed=17):
        """Use the current thought to emit the first character. Set the budget for later ones."""
        if self.logits is None or len(self.logits) != 1:
            raise ValueError("Generate requires one input stream")
        if length < 0 or temperature < 0 or steps < 0:
            raise ValueError("Length, temperature and step count must be nonnegative")
        gen = torch.Generator().manual_seed(seed)
        out = []
        for i in range(length):
            if i:
                self.think(steps)
            logits = self.probabilities()[0]
            if temperature:
                token = int(
                    torch.multinomial((logits / temperature).softmax(-1), 1, generator=gen).item()
                )
            else:
                token = int(logits.argmax())
            out.append(token)
            self.ingest(torch.tensor([[token]]))
        return self.alpha.decode(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("text")
    p.add_argument("--auto", action="store_true", help="Use the trained silent-step controller")
    p.add_argument(
        "--auto-before",
        action="store_true",
        help="Let the controller choose steps before additional input",
    )
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--before", type=int, default=0, help="Silent steps before additional input")
    p.add_argument("--append", action="append", default=[])
    p.add_argument("--wait", action="store_true")
    p.add_argument("--steps", type=int, default=4, help="Silent steps before each emitted character")
    p.add_argument("--first", type=int, help="Override fixed steps before the first character only")
    p.add_argument("--length", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--trace", type=Path)
    p.add_argument("--no-commit", action="store_true")
    args = p.parse_args()
    if (
        not args.text
        or args.length < 0
        or args.temperature < 0
        or args.steps < 0
        or args.before < 0
        or (args.first is not None and args.first < 0)
        or args.limit < 1
    ):
        p.error("Need nonempty input, nonnegative length, steps and temperature, and positive limit")
    if args.auto and args.first is not None:
        p.error("Use either --auto or --first")
    if args.before and args.auto_before:
        p.error("Use either --before or --auto-before")
    torch.set_num_threads(1)
    net, alpha = load(args.checkpoint)
    if args.no_commit:
        net.commit = False
    session = Session(net, alpha)
    log = []

    def silent(n):
        if n < 0:
            raise ValueError("Steps must be nonnegative")
        for _ in range(n):
            prev = session.workspace.work
            session.think()
            if args.trace:
                diff = (session.workspace.work - prev).norm(dim=-1)[0]
                log.append(
                    {
                        "event": "tick",
                        "delta": round(diff.norm().item(), 6),
                        "changed_slots": int((diff > 1e-4).sum()),
                    }
                )

    def receive(text):
        session.feed(text)
        log.append({"event": "input", "text": text})

    if args.auto or args.auto_before:
        stopper = load_stopper(args.checkpoint)

    def settle():
        steps, capped = session.settle(stopper, args.limit)
        log.append({"event": "settle", "steps": int(steps.item()), "capped": bool(capped.item())})

    receive(args.text)
    if args.auto_before:
        settle()
    else:
        silent(args.before)
    for text in args.append:
        receive(text)
    if args.wait:
        for text in sys.stdin:
            receive(text)
    if args.auto:
        out = ""
        for i in range(args.length):
            settle()
            out += session.generate(1, temperature=args.temperature, seed=17 + i)
    else:
        silent(args.steps if args.first is None else args.first)
        out = session.generate(args.length, args.steps, args.temperature)
    log.append(
        {"event": "output", "text": out, "steps_between_characters": None if args.auto else args.steps}
    )
    if args.trace:
        args.trace.write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(out)


if __name__ == "__main__":
    main()
