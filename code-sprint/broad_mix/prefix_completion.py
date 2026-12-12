"""Generate a function body given only a public, explicit positional signature."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn.utils.rnn import pad_sequence

from architecture.common import encode_source
from architecture.generate import generate, load
from architecture.lex import BOS, EOS, PAD, SIGNATURE, formals
from benchmark.evaluate import individual, metrics, read_jsonl


def public_prefix(prompt):
    match = SIGNATURE.match(prompt)
    if not match:
        return None
    if not match[1].strip():
        return "def solve():\n"
    names, end = formals(prompt)
    if not end:
        return None
    return "def solve(" + ", ".join(names) + "):\n"


@torch.inference_mode()
def complete_batch(model, prompts, prefix_tokens, total_tokens):
    memory = model.encode(prompts)
    logits, state = model.decode(memory, prefix_tokens)
    prefix_len = prefix_tokens.size(1)-1
    max_additional = max(0,total_tokens-prefix_len)
    logits = logits[:, -1:]
    finished = torch.zeros(len(prompts), 1, dtype=torch.bool, device=prompts.device)
    additional = []
    for i in range(max_additional):
        logits[..., :EOS] = -torch.inf
        token = logits.argmax(-1).masked_fill(finished,EOS)
        additional.append(token)
        finished |= token.eq(EOS)
        if finished.all() or i+1 == max_additional:
            break
        logits,state=model.decode(memory,token,state)
    return torch.cat((prefix_tokens[:,1:],*additional),dim=1).tolist()


def complete(model,vocab,inputs,max_tokens=192,batch=48):
    groups=defaultdict(list)
    fallback=[]
    predictions={}
    for inp in inputs:
        prefix=public_prefix(inp["prompt"])
        if prefix is None:
            fallback.append(inp)
            continue
        bind=vocab.bindings(inp["prompt"])
        ids=vocab.encode(prefix,bind)
        if len(ids)>=max_tokens:
            fallback.append(inp)
            continue
        groups[len(ids)].append((inp,bind,ids))
    for group in groups.values():
        for start in range(0,len(group),batch):
            items=group[start:start+batch]
            xs=pad_sequence([encode_source(vocab,r["prompt"],b) for r,b,_ in items],
                            batch_first=True,padding_value=PAD)
            prefixes=torch.tensor([[BOS,*ids] for _,_,ids in items],dtype=torch.long)
            for (record,bind,_),ids in zip(items,complete_batch(model,xs,prefixes,max_tokens)):
                predictions[record["id"]]=dict(id=record["id"],code=vocab.decode(ids,bind))
    if fallback:
        records,_=generate(model,vocab,fallback,batch_size=batch,max_new_tokens=max_tokens)
        predictions.update((row["id"],row) for row in records)
    return predictions,len(inputs)-len(fallback)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks",type=Path,required=True)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    tasks=read_jsonl(args.tasks)
    if {r["split"] for r in tasks.values()} != {"val"}:
        raise ValueError("Body-completion comparison is validation-only.")
    cfg=json.loads((args.run/"config.json").read_text())
    model,vocab,meta=load(args.run/"last.pt")
    if meta["step"]!=cfg["steps"]:
        raise ValueError("Use the trained final step.")
    inputs=[dict(id=r["id"],prompt=r["prompt"]) for r in tasks.values()]
    t0=time.process_time()
    pred,assigned=complete(model,vocab,inputs)
    sec=time.process_time()-t0
    score=metrics(list(individual(tasks,pred)))
    score.update(prefix_supplied=assigned,predict_cpu_sec=round(sec,5),max_total_tokens=192,
                 task_sha256=hashlib.sha256(args.tasks.read_bytes()).hexdigest(),
                 checkpoint_sha256=hashlib.sha256((args.run/"last.pt").read_bytes()).hexdigest())
    out=json.dumps(score,indent=2)+"\n"
    args.out.write_text(out)
    print(score["passed"],score["n"],score["statuses"])


if __name__=="__main__":
    main()
