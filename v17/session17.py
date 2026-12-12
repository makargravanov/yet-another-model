"""Incremental text, optional silent work and independent continuations."""

import argparse
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from objects import Stopper, load, load_stop

# isort: split
from workspace import BaseState


class Session:
    def __init__(self, net, compact=True):
        self.net = net
        self.compact = compact
        self.alpha = net.alpha
        self.base = BaseState()
        self.state = None
        self.route = None
        self.logits = None
        self.ready = False

    @torch.inference_mode()
    def fork(self):
        other = Session(self.net, self.compact)
        for k in ("base", "state", "route", "logits", "ready"):
            setattr(other, k, deepcopy(getattr(self, k)))
        return other

    @torch.inference_mode()
    def ingest(self, ids):
        if ids.ndim != 2 or ids.size(1) == 0:
            raise ValueError("Expected a nonempty batch of character sequences")
        self.logits = self.net.base.scan(ids, self.base)[:, -1].clone()
        self.state, route, flags = self.net.objects.ingest(
            self.net.emb, ids, self.state, compact=self.compact
        )
        self.route = route[:, -1].clone()
        self.ready = False
        return flags

    def feed(self, text):
        if text:
            return self.ingest(torch.tensor([self.alpha.encode(text)]))

    @torch.inference_mode()
    def think(self, n=1):
        if self.state is None or n < 0:
            raise ValueError("Need input and a nonnegative step count")
        for _ in range(n):
            self.net.objects.tick(self.state)
        self.ready = self.ready or n > 0

    @torch.inference_mode()
    def settle(self, stopper, limit=16):
        if self.state is None or limit < 1:
            raise ValueError("Need input and a positive limit")
        mem = self.net.objects
        s = self.state
        live = torch.arange(len(self.logits))
        counts = torch.zeros_like(live)
        address = mem.address(s)
        for _ in range(limit):
            part = replace(
                s, edges=s.edges[live], work=s.work[live], values=s.values[live], pending=s.pending[live]
            )
            mem.tick(part)
            done = stopper(Stopper.features(address[live], part.pending)) >= 0
            s.pending[live] = part.pending
            s.work[live] = part.work
            counts[live] += 1
            live = live[~done]
            if not len(live):
                break
        self.ready = True
        exhausted = torch.zeros_like(counts, dtype=torch.bool)
        exhausted[live] = True
        return counts, exhausted

    @torch.inference_mode()
    def probabilities(self):
        if self.logits is None:
            raise ValueError("Need input before reading")
        if not self.ready:
            return self.logits.log_softmax(-1)
        mem = self.net.objects
        return mem.output(self.net.emb, mem.read(self.state), self.route, self.logits)

    @torch.inference_mode()
    def generate(self, length=2, steps=4, temperature=0.0, seed=17):
        """Use current state for the first character and run 'steps' before later characters."""
        if self.state is None or len(self.logits) != 1 or min(length, temperature, steps) < 0:
            raise ValueError("Need one stream and nonnegative budgets")
        gen = torch.Generator().manual_seed(seed)
        out = []
        for i in range(length):
            if i:
                self.think(steps)
            logits = self.probabilities()[0]
            idx = (
                int(logits.argmax())
                if not temperature
                else int(torch.multinomial((logits / temperature).softmax(-1), 1, generator=gen))
            )
            out.append(idx)
            self.ingest(torch.tensor([[idx]]))
        return self.alpha.decode(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("text")
    parser.add_argument("--append", action="append", default=[])
    parser.add_argument("--wait", action="store_true", help="Receive further lines on stdin until EOF")
    parser.add_argument("--before", type=int, default=0, help="Steps before additional input")
    parser.add_argument("--steps", type=int, default=4, help="Fixed steps per emitted character")
    parser.add_argument("--first", type=int, help="Override the first character's budget")
    parser.add_argument("--auto", action="store_true", help="Use a trained stopping policy")
    parser.add_argument("--limit", type=int, default=16)
    parser.add_argument("--length", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if (
        not args.text
        or min(args.steps, args.before, args.length, args.temperature, args.first or 0) < 0
        or args.limit < 1
    ):
        parser.error("Need text, nonnegative budgets and a positive limit")
    if args.auto and (args.first is not None or not args.checkpoint.with_suffix(".stop.pt").exists()):
        parser.error("Use --auto with a trained stopping checkpoint and no --first")
    torch.set_num_threads(1)
    net = load(args.checkpoint)
    s = Session(net)
    events = []
    span = ""

    def receive(text):
        nonlocal span
        if not text:
            return
        flags = s.feed(text)
        if args.trace:
            # Decoded threshold crossings are for display only. Inference uses soft spans.
            predicted = []
            for pos, (c, gates) in enumerate(zip(text, flags[0].sigmoid().tolist(), strict=True)):
                for name, p in zip(("key", "allocate", "query"), gates[1:], strict=True):
                    if p >= 0.5:
                        predicted.append({"position": pos, "gate": name, "p": round(p, 5), "span": span})
                span = span + c if gates[0] >= 0.5 else ""
            events.append(
                {
                    "input": text,
                    "gates": predicted,
                    "cells": s.state.keys.size(1),
                    "edges": s.state.edges[0].round(decimals=5).tolist(),
                }
            )

    def think(n):
        for _ in range(n):
            prev = s.state.work
            s.think()
            if args.trace:
                events.append({"step_delta": round((s.state.work - prev).norm().item(), 5)})

    receive(args.text)
    think(args.before)
    for more in args.append:
        receive(more)
    if args.wait:
        import sys

        for line in sys.stdin:
            receive(line)
    if args.auto:
        stopper = load_stop(args.checkpoint)
    out = ""
    for j in range(args.length):
        if args.auto:
            counts, capped = s.settle(stopper, args.limit)
            if args.trace:
                events.append({"steps": int(counts.item()), "budget_exhausted": bool(capped.item())})
        else:
            think(args.first if j == 0 and args.first is not None else args.steps)
        if args.trace:
            weights = net.objects.address(s.state)[0, 0].tolist()
            events.append(
                {
                    "address": [round(p, 5) for p in weights],
                    "route": [round(p, 5) for p in s.route[0].softmax(-1).tolist()],
                }
            )
        token = s.generate(1, temperature=args.temperature, seed=17 + j)
        out += token
        if args.trace:
            events.append({"emitted": token})
    if args.trace:
        args.trace.write_text(json.dumps(events, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(out, end="")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
