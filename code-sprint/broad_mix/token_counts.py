"""Static token coverage comparison, no fitting on validation data."""
import argparse
import hashlib
import json
from pathlib import Path
import time

from architecture.hybrid import HybridVocabulary
from architecture.lex import Vocabulary
from benchmark.evaluate import read_jsonl


def count(vocab,rows):
    source=target=0
    for r in rows:
        binding=vocab.bindings(r["prompt"])
        source+=2+len(vocab.encode_source(r["prompt"],binding))
        target+=2+len(vocab.encode(r["code"],binding))
    return dict(source=source,target=target,n=len(rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit",type=Path,required=True)
    parser.add_argument("--train",type=Path,required=True)
    parser.add_argument("--dev",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    fit,train,dev=(list(read_jsonl(p).values()) for p in (args.fit,args.train,args.dev))
    if any(r["split"]!="train" for r in fit+train) or any(r["split"]!="val" for r in dev):
        raise ValueError("Keep training and validation roles separate")
    texts=[r[k] for r in fit for k in ("prompt","code")]
    results={}
    for name,kind in [("lexical",Vocabulary),("hybrid",HybridVocabulary)]:
        started=time.process_time()
        v=kind.fit(texts,1024,symbols=8,arg_slots=4)
        sec=time.process_time()-started
        if len(v.tokens)!=1024:
            raise ValueError("Expected matched 1,024-token capacity")
        results[name]=dict(vocab_size=len(v.tokens),fit_cpu_s=round(sec,4),
            train=count(v,train),dev=count(v,dev),merges=len(getattr(v,"merges",())))
    results["checksums"]={n:hashlib.sha256(getattr(args,n).read_bytes()).hexdigest()
                          for n in ("fit","train","dev")}
    encoded=json.dumps(results,indent=2)+"\n"
    args.out.write_text(encoded)
    print(encoded,end="")


if __name__=="__main__":
    main()
