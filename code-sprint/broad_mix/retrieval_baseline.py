"""One fixed prompt-only non-neural comparator on size-controlled data."""
import argparse
import json
from pathlib import Path
import time

from benchmark.evaluate import evaluate, read_jsonl
from natural_mix.retrieval import retrieval


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,required=True)
    parser.add_argument("--dev",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    train,dev=(read_jsonl(p) for p in (args.train,args.dev))
    if (train.keys() & dev.keys() or {r["split"] for r in train.values()}!={"train"}
            or {r["split"] for r in dev.values()}!={"val"}):
        raise ValueError("Use disjoint train and dev only")
    t0=time.process_time()
    picks=retrieval(list(train.values()),[dict(id=r["id"],prompt=r["prompt"]) for r in dev.values()])
    elapsed=time.process_time()-t0
    pass1=any5=0
    for uid,q in dev.items():
        scores=[evaluate(code,q["cases"],q.get("entry_point","solve"))["passed"]
                for _,_,code in picks[uid][:5]]
        pass1+=bool(scores and scores[0])
        any5+=any(scores)
    result=dict(train=len(train),val=len(dev),passed=pass1,oracle_top5=any5,
                total_index_and_rank_cpu_sec=round(elapsed,6),
                note="Same-arity train answer copied from prompt-only TF-IDF (word and character trigrams). Top-5 oracle sees dev values and is diagnostic only.")
    rendered=json.dumps(result,indent=2)+"\n"
    args.out.write_text(rendered)
    print(rendered,end="")


if __name__=="__main__":
    main()
