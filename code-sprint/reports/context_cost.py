"""CPU latency and incremental tensor storage on a fixed training-only token tape."""
from argparse import ArgumentParser
import json
from pathlib import Path
import statistics
import time

import torch

from architecture.common import encode_source, fingerprint
from architecture.generate import load
from architecture.lex import BOS, EOS, PAD
from architecture.models import parameter_count
from benchmark.evaluate import read_jsonl
from reports.speed import state_bytes


MODELS = ("stencil", "rotary", "rclock")
LENGTHS = (64, 256, 1024, 2048)
OUTPUTS = (64, 256)
SAMPLES = 5


def token_tape(vocab, path):
    rows = read_jsonl(path)
    if {r["split"] for r in rows.values()} != {"train"}:
        raise ValueError("This timing uses only train prompts")
    ids = []
    for row in rows.values():
        prompt=row["prompt"]
        t=encode_source(vocab,prompt,vocab.bindings(prompt)).tolist()[1:-1]
        ids.extend(t)
        if len(ids) >= LENGTHS[-1]:
            break
    if len(ids) < LENGTHS[-1]:
        raise ValueError("Input tape shorter than maximum length")
    return ids


@torch.inference_mode()
def measure(model, src, horizon):
    t0=time.process_time_ns()
    memory=model.encode(src)
    t1=time.process_time_ns()
    state=None
    token=torch.tensor([[BOS]])
    for _ in range(horizon):
        logits, state = model.decode(memory,token,state)
        logits[..., :EOS] = -torch.inf
        token = logits[:,-1].argmax(dim=-1,keepdim=True)
    t2=time.process_time_ns()
    return dict(encode_ms=(t1-t0)/1e6, decode_ms=(t2-t1)/1e6,
                encoder_state_bytes=state_bytes(memory), decoder_state_bytes=state_bytes(state))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("reports/context-cost.json"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    runs=Path("broad_mix/runs")
    train=Path("broad_mix/cache/broad-train.jsonl")
    paths={k:runs/(k+"-w128-17")/"last.pt" for k in MODELS}
    models={}
    cfgs={}
    tape=None
    for name,p in paths.items():
        model,vocab,meta=load(p)
        if meta["step"]!=1800:
            raise ValueError("Expected the fixed broad-English checkpoint")
        ids=token_tape(vocab,train)
        if tape is not None and ids!=tape:
            raise ValueError("Model uses a different token tape")
        tape=ids
        models[name]=model
        cfgs[name]=dict(checkpoint=fingerprint(p),parameters=parameter_count(model))
    out=dict(threads=1,torch=str(torch.__version__),samples=SAMPLES,
             tape_source_sha256=fingerprint(train),models=cfgs,conditions=[])
    for n in LENGTHS:
        src=torch.tensor([[BOS,*tape[:n-2],EOS]])
        if torch.any(src==PAD):
            raise ValueError("All input positions should be present")
        for horizon in OUTPUTS:
            times={name:[] for name in MODELS}
            for model in models.values():
                measure(model,src,horizon)
            for i in range(SAMPLES):
                for name in MODELS[::(-1 if i%2 else 1)]:
                    times[name].append(measure(models[name],src,horizon))
            row=dict(source_tokens=n,decode_tokens=horizon,cohorts={})
            for name, measurements in times.items():
                row["cohorts"][name] = {
                    k:round(statistics.median(t[k] for t in measurements),4) if k.endswith("_ms")
                    else measurements[0][k] for k in measurements[0]
                }
            out["conditions"].append(row)
            print(n,horizon,row["cohorts"],flush=True)
    args.out.write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
