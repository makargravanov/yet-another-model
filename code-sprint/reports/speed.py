"""Model-kernel latency probe. Random tokens; not an accuracy or coding benchmark."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import torch
from architecture.models import build, parameter_count


def tensors(x):
    if torch.is_tensor(x):
        yield x
    elif isinstance(x,(tuple,list)):
        for t in x:
            yield from tensors(t)


def state_bytes(x):
    seen=set()
    size=0
    for t in tensors(x):
        s=t.untyped_storage()
        key=(t.device,s.data_ptr())
        if key not in seen:
            seen.add(key)
            size+=s.nbytes()
    return size


@torch.inference_mode()
def one(model, prompt, steps):
    t0=time.perf_counter_ns()
    memory=model.encode(prompt)
    t1=time.perf_counter_ns()
    state=None
    token=torch.ones((prompt.size(0),1),dtype=torch.long)
    for _ in range(steps):
        logits,state=model.decode(memory,token,state)
        token=logits[:,-1].argmax(dim=-1,keepdim=True)
    t2=time.perf_counter_ns()
    return (t1-t0)/1e6,(t2-t1)/1e6,state_bytes(memory),state_bytes(state)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width",type=int,default=96)
    parser.add_argument("--vocab",type=int,default=512)
    parser.add_argument("--samples",type=int,default=5)
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--out",type=Path,default=Path("reports/kernel-speed.json"))
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    rng=torch.Generator().manual_seed(7)
    rows=[]
    for nsteps in (32,128):
        for prompt_length in (32,128,512,1024):
            prompt=torch.randint(3,args.vocab,(1,prompt_length),generator=rng)
            models={kind:build(kind,args.vocab,width=args.width).eval()
                    for kind in ("memory","transformer")}
            for model in models.values():
                one(model,prompt,nsteps)
            values={k:[] for k in models}
            for repeat in range(args.samples):
                for kind in list(models)[::(-1 if repeat % 2 else 1)]:
                    values[kind].append(one(models[kind],prompt,nsteps))
            for kind,v in values.items():
                enc,dec,tape,cache=map(statistics.median,zip(*v))
                rows.append(dict(kind=kind,params=parameter_count(models[kind]),prompt_tokens=prompt_length,
                                 decode_tokens=nsteps,encoder_ms=round(enc,4),decoder_ms=round(dec,4),
                                 encoded_bytes=tape,decode_cache_bytes=cache))
    rp=dict(torch=str(torch.__version__),threads=args.threads,arch=platform.machine(),
            samples=args.samples,vocab=args.vocab,width=args.width,rows=rows)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(rp,indent=2)+"\n")
    for row in rows:
        print(row)


if __name__=="__main__":
    main()
