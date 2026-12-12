"""Matched v16 writer comparison on pinned upstream code and frozen v15 weights."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch import nn

from architecture.models import parameter_count
from architecture.recursive_controller import RecursiveController


class WriterInput(nn.Module):
    """Expose the GRU's latest-feature and batch-slicing interface to v16."""
    def __init__(self, budget, width, chunk_size=16):
        super().__init__()
        self.project = nn.Linear(96, width)
        with torch.random.fork_rng(devices=[]):
            base = parameter_count(self.project) + parameter_count(
                RecursiveController(width, 1, 0.0, chunk_size, heads=2))
        inner = 1 + round((budget - base) / (2 * width + 1))
        self.recursive = RecursiveController(width, inner, 0.0, chunk_size, heads=2)

    def forward(self, inputs, hidden=None):
        x = self.project(inputs)
        if hidden is None:
            state = x.new_zeros((1, x.shape[0], x.shape[-1]))
        else:
            state = hidden[1:2].transpose(0, 1), hidden[2:].transpose(0, 1)
        features, (carry, chunk) = self.recursive(x, state)
        return features, torch.cat((features[:, -1:], carry, chunk), dim=1).transpose(0, 1)


def replay_english(alpha, seed, path, original_examples):
    """Use the same checked local English corpus in both arms, not upstream books."""
    rng = random.Random(70881 + seed)
    chunks = [json.loads(s)["text"] for s in path.read_text().splitlines()]
    chunks = [s for s in chunks if len(s) >= 80]
    if not chunks:
        raise ValueError("No replay excerpts at least 80 characters long")
    while True:
        texts = []
        for _ in range(4):
            chunk = rng.choice(chunks)
            start = rng.randrange(len(chunk) - 79)
            texts.append(chunk[start:start+80])
        for kind in ("write", "story"):
            texts.extend("".join(row) for g in original_examples(rng, kind, 4) for row in g)
        ids = [torch.tensor(alpha.encode(s)) for s in texts]
        yield nn.utils.rnn.pad_sequence(ids, batch_first=True)


def checks(seed, build):
    from session16 import Session
    net, alpha = build(seed, True)
    net.eval()
    source = "n = 8\nk = 9\nx = n\ny = k\nb = y\nz = x\na = z\nv = b\n"
    text = source + "print(a)\n"
    with torch.inference_mode():
        x = torch.tensor([alpha.encode(text)])
        emb = net.emb[x]
        yy, h = net.writer.input(emb)
        rr = []
        hs = None
        for chunk in emb.split(7,dim=1):
            o, hs = net.writer.input(chunk, hs)
            rr.append(o)
        torch.testing.assert_close(torch.cat(rr,1), yy, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(hs,h,atol=1e-5,rtol=1e-4)
        session = Session(net,alpha)
        session.feed(source)
        session.think(3)
        fork = session.fork()
        fork.feed("print(a)\n")
        fork.think(1)
        assert len(fork.generate(2)) == 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream",type=Path,required=True)
    parser.add_argument("--variant",choices=("gru","recursive"),required=True)
    parser.add_argument("--seed",type=int,choices=(17,83),required=True)
    parser.add_argument("--steps",type=int,default=850)
    parser.add_argument("--replay",type=Path,default=Path("corpus/cache/pretrain.jsonl"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    sys.path.insert(0,str(args.upstream.resolve()/"v16"))
    import workspace
    import train16
    import bench16

    out=Path("recursive_controller/runs/v16") / f"{args.variant}-{args.seed}"
    out.mkdir(exist_ok=True,parents=True)
    original=workspace.start

    def build(seed,commit):
        model,alpha=original(seed,commit)
        if args.variant=="recursive":
            budget=parameter_count(model.writer.input)
            model.writer.input=WriterInput(budget,workspace.H)
        return model,alpha

    checks(args.seed,build)
    train16.ROOT=out
    train16.start=build
    train16.replay=lambda alpha,seed: replay_english(alpha,seed,args.replay,train16.examples)
    path=out/f"write-{args.seed}.pt"
    if not path.exists():
        train16.train(args.seed,True,args.steps)
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["steps"] != args.steps:
        raise ValueError("Checkpoint uses another budget")
    model,alpha=build(args.seed,True)
    model.writer.load_state_dict(ck["writer"])
    model.eval()
    report=dict(variant=args.variant,seed=args.seed,train_cpu_seconds=ck["history"][-1]["cpu"],
                steps=args.steps,writer_parameters=ck["params"],folds={},
                replay_sha256=hashlib.sha256(args.replay.read_bytes()).hexdigest())
    cases=bench16.scenarios()
    for name in ("ask_0","ask_1","ask_2","ask_3","extra_4","extra_6","fresh","prefix","overwrite"):
        rows=[row for group in cases[name] for row in group]
        started=time.process_time()
        predicted=bench16.answer(model,alpha,rows,before=3,after=1)
        duration=time.process_time()-started
        expected=[r[2] for r in rows]
        if len(predicted)!=len(expected):
            raise ValueError("Wrong number of answers")
        report["folds"][name]=dict(n=len(rows),pass_count=sum(a==b for a,b in zip(predicted,expected)),
                                    cpu_seconds=round(duration,4))
    (out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
