"""Append a train-only nearest related program, never a held-out solution."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

from benchmark.evaluate import read_jsonl
from natural_mix.retrieval import prompt_features, vector, weight

NOTE="\nRelated practice code (may implement a different task):\n"
LIMIT=720


class Index:
    def __init__(self,train):
        raw=[(r,*prompt_features(r)) for r in train if 0<len(r["code"].encode())<=LIMIT]
        if not raw:
            raise ValueError("No eligible short training examples")
        self.idf=[weight([f[i] for _,_,f in raw]) for i in range(2)]
        self.postings=defaultdict(list)
        self.by_arity=defaultdict(list)
        self.rows={}
        for r,arity,features in sorted(raw,key=lambda v:v[0]["id"]):
            uid=r["id"]
            self.rows[uid]=r
            self.by_arity[arity].append(uid)
            for i,channel in enumerate(features):
                for piece,x in vector(channel,self.idf[i]).items():
                    self.postings[arity,i,piece].append((uid,x))

    def nearest(self,query,forbid_group=False):
        arity,features=prompt_features(query)
        rank=defaultdict(float)
        for i,channel in enumerate(features):
            for piece,pos in vector(channel,self.idf[i]).items():
                for uid,value in self.postings.get((arity,i,piece),()):
                    rank[uid]+=(0.65 if i==0 else .35)*value*pos
        group=query.get("group_sha256") or query.get("internal_group")
        permitted=(uid for uid in self.by_arity[arity]
                   if uid!=query["id"] and (not forbid_group or not group
                      or (self.rows[uid].get("group_sha256") or self.rows[uid].get("internal_group"))!=group))
        choice=min(permitted, key=lambda uid:(-rank.get(uid,0),uid),default=None)
        return self.rows[choice] if choice is not None else None


def append(query,source):
    if source is None:
        return query
    return dict(query,prompt=query["prompt"]+NOTE+source["code"],retrieved_id=source["id"])


def write(path,rows):
    payload="".join(json.dumps(r,ensure_ascii=True)+"\n" for r in rows).encode()
    path.write_bytes(payload)
    return dict(n=len(rows),with_retrieval=sum("retrieved_id" in r for r in rows),
                sha256=hashlib.sha256(payload).hexdigest())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train",type=Path,required=True)
    parser.add_argument("--broad-dev",type=Path,default=Path("broad_mix/cache/broad-val.jsonl"))
    parser.add_argument("--mbpp-dev",type=Path,default=Path("benchmark/cache/mbpp/val.jsonl"))
    parser.add_argument("--out",type=Path,default=Path("broad_mix/cache/retrieval"))
    args=parser.parse_args()
    train,broad,mbpp=(read_jsonl(p) for p in (args.train,args.broad_dev,args.mbpp_dev))
    if ({r["split"] for r in train.values()}!={"train"}
            or {r["split"] for r in [*broad.values(),*mbpp.values()]}!={"val"}
            or train.keys()&(broad.keys()|mbpp.keys())):
        raise ValueError("Only train targets index the isolated dev partitions")
    started=time.process_time()
    index=Index(train.values())
    args.out.mkdir(parents=True,exist_ok=True)
    result={name:write(args.out/(name+".jsonl"),
                       [append(q,index.nearest(q,forbid_group=True)) for q in rows.values()])
            for name,rows in [("train",train),("broad-val",broad),("mbpp-val",mbpp)]}
    result.update(indexed=len(index.rows),candidate_code_byte_limit=LIMIT,
                  prep_cpu_s=round(time.process_time()-started,4))
    encoded=json.dumps(result,indent=2)+"\n"
    (args.out/"manifest.json").write_text(encoded)
    print(encoded,end="")


if __name__=="__main__":
    main()
