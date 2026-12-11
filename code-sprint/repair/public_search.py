"""One greedy attempt, then fixed-budget sampling; select only on public cases."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import torch
from torch.nn.utils.rnn import pad_sequence
from architecture.common import encode_prompt, rows
from architecture.generate import generate, load
from architecture.lex import BOS, EOS, PAD
from benchmark.evaluate import evaluate, individual, metrics


@torch.inference_mode()
def sampled(model,vocab,inputs,generator,temperature,max_new_tokens,batch_size):
    answers={}
    total=0
    for start in range(0,len(inputs),batch_size):
        batch=inputs[start:start+batch_size]
        bindings=[vocab.bindings(row["prompt"]) for row in batch]
        prompts=pad_sequence([encode_prompt(vocab,row["prompt"],slots)
                              for row,slots in zip(batch,bindings)],batch_first=True,padding_value=PAD)
        memory=model.encode(prompts)
        token=prompts.new_full((len(batch),1),BOS)
        done=torch.zeros_like(token,dtype=torch.bool)
        state, parts=None,[]
        for _ in range(max_new_tokens):
            logits,state=model.decode(memory,token,state)
            logits[..., :EOS]=-torch.inf
            dist=(logits[:,-1,:]/temperature).softmax(-1)
            token=torch.multinomial(dist,1,generator=generator).masked_fill(done,EOS)
            parts.append(token)
            done|=token.eq(EOS)
            if done.all():
                break
        for row,ids,bind in zip(batch,torch.cat(parts,dim=1).tolist(),bindings):
            total+=ids.index(EOS)+1 if EOS in ids else len(ids)
            answers[row["id"]]={"id":row["id"],"code":vocab.decode(ids,bind)}
    return answers,total


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--public-size",type=int,default=4)
    parser.add_argument("--max-attempts",type=int,default=4)
    parser.add_argument("--temperature",type=float,default=0.6)
    parser.add_argument("--max-new-tokens",type=int,default=192)
    parser.add_argument("--seed",type=int,default=901)
    args=parser.parse_args()
    if args.public_size<1 or args.max_attempts<1 or args.temperature<=0:
        raise ValueError("positive public size, attempts and temperature required")
    torch.set_num_threads(1)
    generator=torch.Generator().manual_seed(args.seed)
    model,vocab,_=load(args.checkpoint)
    tasks=[r for r in rows(args.tasks) if len(r["cases"])>args.public_size]
    by_id={row["id"]:row for row in tasks}
    private={id_:dict(row,cases=row["cases"][args.public_size:]) for id_,row in by_id.items()}
    def public(id_,candidate):
        task=by_id[id_]
        return evaluate(candidate["code"],task["cases"][:args.public_size],task.get("entry_point","solve"))
    start,cpu=time.monotonic(),time.process_time()
    greedy,stats=generate(model,vocab,tasks,max_new_tokens=args.max_new_tokens)
    first={p["id"]:p for p in greedy}
    chosen=first.copy()
    scores={uid:public(uid,p) for uid,p in chosen.items()}
    total_tokens=stats["generated_tokens"]
    total_attempts=len(tasks)
    rounds=[]
    for step in range(1,args.max_attempts):
        todo=[by_id[uid] for uid in by_id if not scores[uid]["passed"]]
        rounds.append(len(todo))
        if not todo:
            break
        candidates,more_tokens=sampled(model,vocab,todo,generator,args.temperature,args.max_new_tokens,48)
        total_attempts+=len(candidates)
        total_tokens+=more_tokens
        for uid,p in candidates.items():
            score=public(uid,p)
            if score["n_passed"]>scores[uid]["n_passed"] or score["passed"]:
                chosen[uid],scores[uid]=p,score
    elapsed=time.monotonic()-start
    elapsed_cpu=time.process_time()-cpu
    base=list(individual(private,first))
    final=list(individual(private,chosen))
    pairs=Counter(("both" if a["passed"] and b["passed"] else
                   "new" if b["passed"] else "regressed" if a["passed"] else "neither")
                  for a,b in zip(base,final))
    report=dict(baseline=metrics(base),final=metrics(final),paired_private=pairs,
                public_size=args.public_size,max_attempts=args.max_attempts,seed=args.seed,
                average_attempts=total_attempts/len(tasks),generated_tokens=total_tokens,
                extra_attempts_by_round=rounds,temperature=args.temperature,
                search_wall_sec=elapsed,search_cpu_sec=elapsed_cpu)
    args.out.mkdir(parents=True,exist_ok=True)
    for filename,records in (("chosen.jsonl",chosen),("first.jsonl",first)):
        (args.out/filename).write_text("".join(json.dumps(r)+"\n" for r in records.values()))
    (args.out/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:report[k] for k in ("paired_private","average_attempts","search_cpu_sec")},indent=2))


if __name__=="__main__":
    main()
