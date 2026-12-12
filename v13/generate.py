"""One text-only interface for literature, questions, or code. No task dispatch."""

import argparse
import sys

import torch

from learn import load
from networks import GraphLM, PlainGRU, Stream


class Session:
    def __init__(self, model, alpha, links=True):
        self.model = model
        self.alpha = alpha
        self.links = links
        self.state = Stream() if isinstance(model, (GraphLM, PlainGRU)) else []
        self.logits = None

    @torch.inference_mode()
    def feed(self, text):
        for token in self.alpha.encode(text):
            self.consume(token)

    def consume(self, token):
        if isinstance(self.model, (GraphLM, PlainGRU)):
            self.logits = self.model.step(token, self.state, links=self.links)
        else:
            self.state.append(token)
            self.state = self.state[-96:]
            self.logits = None

    @torch.inference_mode()
    def generate(self, n, temp=0.8, seed=17, top_k=16):
        rng = torch.Generator().manual_seed(seed)
        out = []
        for _ in range(n):
            if self.logits is None:
                if isinstance(self.model, (GraphLM, PlainGRU)) or not self.state:
                    raise ValueError("Provide some initial text")
                self.logits = self.model(torch.tensor([self.state]))[0, -1]
            if not temp:
                token = int(self.logits.argmax())
            else:
                values, ids = self.logits.topk(top_k)
                which = torch.multinomial((values / temp).softmax(-1), 1, generator=rng)
                token = int(ids[which].item())
            out.append(token)
            self.consume(token)
        return self.alpha.decode(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("prompt")
    p.add_argument("--append", action="append", default=[])
    p.add_argument("--wait", action="store_true", help="read additional chunks until EOF")
    p.add_argument("--length", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    torch.set_num_threads(1)
    session = Session(*load(args.checkpoint))
    session.feed(args.prompt)
    for extra in args.append:
        session.feed(extra)
    if args.wait:
        for chunk in sys.stdin:
            session.feed(chunk)
    print(session.generate(args.length, args.temperature, args.seed))
