"""One-thread latency for the dense and shortlisted CursorMemory, random weights."""
import argparse
import json
from pathlib import Path
import statistics
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from architecture.models import CursorMemory, parameter_count
from reports.speed import one
from routing.block_memory import BlockMemory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("reports/routing-speed.json"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    rng=torch.Generator().manual_seed(74)
    dense=CursorMemory(512,width=96).eval()
    routed=BlockMemory(512,width=96,block_size=8,top_blocks=2).eval()
    routed.load_state_dict(dense.state_dict())
    designs=dict(dense=dense,routed=routed)
    rows=[]
    for n in (64,256,1024,4096):
        x=torch.randint(3,512,(1,n),generator=rng)
        samples={k:[] for k in designs}
        for v in designs.values():
            one(v,x,64)
        for i in range(5):
            for k in list(designs)[::(-1 if i%2 else 1)]:
                samples[k].append(one(designs[k],x,64))
        for kind,s in samples.items():
            a,b,c,d=map(statistics.median,zip(*s))
            rows.append(dict(kind=kind,params=parameter_count(designs[kind]),prompt_tokens=n,
                             decode_tokens=64,encoder_ms=round(a,4),decoder_ms=round(b,4),
                             encoded_bytes=c,decode_cache_bytes=d))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(rows,indent=2)+"\n")
    for row in rows:
        print(row)


if __name__=="__main__":
    main()
