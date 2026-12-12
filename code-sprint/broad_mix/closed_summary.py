"""Condense already-scored closed tests, without any prompt or code."""
import argparse
import hashlib
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def small(metrics):
    return {k:metrics[k] for k in ("n","passed","pass_at_1","syntax_rate",
                                   "supported_rate","statuses")}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--frozen",type=Path,default=Path("broad_mix/frozen-closed"))
    parser.add_argument("--scores",type=Path,default=Path("broad_mix/final-eval"))
    args=parser.parse_args()
    frozen,scores=args.frozen,args.scores
    selection=load(frozen/"selection.json")
    out={"selection_sha256":digest(frozen/"selection.json"),"generators":{},"retrieval":{}}
    for suite,b in selection["benchmarks"].items():
        recipe=frozen/(suite+"-recipe.json")
        if digest(recipe)!=b["recipe_sha256"]:
            raise ValueError(f"{suite}: recipe altered")
        data=load(recipe)
        results=load(scores/suite/"summary.json")
        refs={m["label"]:m for m in data["models"]}
        if results.keys()!=refs.keys() or len(refs)!=b["models"]:
            raise ValueError(f"{suite}: missing generator results")
        rows={}
        for label,s in results.items():
            ref=refs[label]
            gen=load(scores/suite/(label+".jsonl.metrics.json"))
            for k,expected in (("input_sha256",ref["input_sha256"]),
                               ("checkpoint_sha256",ref["checkpoint_sha256"])):
                if gen[k]!=expected:
                    raise ValueError(f"{label}: different {k}")
            rows[label]=dict(**small(s),
                             **{k:ref[k] for k in ("cohort","context","seed","width","params","steps","train_cpu_sec")},
                             inference_cpu_sec=gen["cpu_sec"])
        out["generators"][suite]=rows
    rk=load(scores/"rerank.json")
    if rk["plan_sha256"]!=selection["rank_plan_sha256"]:
        raise ValueError("Wrong lookup results")
    for suite,b in selection["benchmarks"].items():
        r=rk[suite]
        out["retrieval"][suite]=dict(methods={k:small(v) for k,v in r["metrics"].items()},
                                    paired=r["paired"],seconds=r["seconds"])
    out["practical_contrasts"]=load(scores/"fresh-contrasts.json")
    args.out.write_text(json.dumps(out,indent=2)+"\n")
    print({k:len(v) for k,v in out["generators"].items()},
          {k:{m:q["passed"] for m,q in v["methods"].items()} for k,v in out["retrieval"].items()})


if __name__=="__main__":
    main()
