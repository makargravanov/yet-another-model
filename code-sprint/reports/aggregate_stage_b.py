"""Group frozen mixed results by task, with regeneration excluded separately."""
from collections import Counter, defaultdict
import json
from pathlib import Path


DIR=Path("reports/stage-b-holdout")
MODELS=("dual","rclock","rotary")


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def main():
    suites={r["id"]:r["suite"] for r in rows(Path("combined/cache/test.jsonl"))}
    scores=json.loads((DIR/"summary.json").read_text())
    output={}
    for seed in (17,83):
        out={}
        decisions={}
        for model in MODELS:
            prefix=f"mixed-{model}-{seed}"
            results=rows(DIR/(prefix+".details.jsonl"))
            mask={q["id"]:q["passed"] for q in results}
            assert mask.keys()==suites.keys()
            decisions[model]=mask
            totals=defaultdict(Counter)
            for uid,passed in mask.items():
                group=totals[suites[uid]]
                group["total"]+=1
                group["passed"]+=passed
                if suites[uid]!="repair":
                    totals["non_repair"]["total"]+=1
                    totals["non_repair"]["passed"]+=passed
            meta=json.loads((DIR/(prefix+".jsonl.metrics.json")).read_text())
            out[model]=dict(by_suite=totals,mixed_pass=scores[prefix]["passed"],mixed_n=scores[prefix]["n"],
                            public_pass=scores[f"literal-public-{model}-{seed}"]["passed"],
                            public_n=scores[f"literal-public-{model}-{seed}"]["n"],
                            independent_pass=scores[f"new-utilities-{model}-{seed}"]["passed"],
                            independent_n=scores[f"new-utilities-{model}-{seed}"]["n"],
                            inference_cpu=meta["cpu_sec"],inference_wall=meta["wall_sec"],
                            generated_tokens=meta["generated_tokens"])
        paired=defaultdict(Counter)
        for id_,group in suites.items():
            a,b=(decisions[m][id_] for m in ("dual","rclock"))
            label="both" if a and b else "dual_only" if a else "rclock_only" if b else "neither"
            paired[group][label]+=1
            if group!="repair":paired["non_repair"][label]+=1
        output[str(seed)]=dict(models=out,dual_vs_rclock=paired)
    path=Path("reports/stage-b-summary.json")
    path.write_text(json.dumps(output,indent=2)+"\n")
    for seed,values in output.items():
        print(seed,{m:(x["mixed_pass"],dict(x["by_suite"]),round(x["inference_cpu"],2))
                    for m,x in values["models"].items()},values["dual_vs_rclock"]["non_repair"])


if __name__=="__main__":
    main()
