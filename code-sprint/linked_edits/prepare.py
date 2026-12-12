"""Use identical code and target actions; vary visible instruction only."""
import hashlib
import json
from pathlib import Path

from benchmark.evaluate import read_jsonl
from broad_edit_action.actions import apply,build_action
from broad_edit_action.semantic_mix import phrasing2
from linked_edits.wording import descriptions


ROOT = Path("linked_edits/cache")
BASE = Path("broad_edit/cache")


def prompt(row,text):
    return row["original"] + "\n# " + text + " Return the full function."


def dump(path,rows):
    data = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode()
    path.write_bytes(data)
    return dict(n=len(rows),sha256=hashlib.sha256(data).hexdigest())


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    train,dev = [read_jsonl(BASE/(role+".jsonl")) for role in ("train","val")]
    if {r["split"] for r in train.values()}!={"train"} or {r["split"] for r in dev.values()}!={"val"}:
        raise ValueError("Wrong task roles")
    data=[]
    rewritten=0
    for uid,r in train.items():
        anchor=descriptions(r["original"]).get((r["old"],r["new"]))
        sample=dict(r,code=build_action(r["old"],r["new"]))
        if anchor and hashlib.sha256(("linked:"+uid).encode()).digest()[0]<128:
            sample["prompt"]=prompt(r,anchor[0])
            rewritten+=1
        if apply(sample["prompt"],sample["code"])!=r["code"]:
            raise ValueError(f"{uid}: changed target")
        data.append(sample)
    out={"train":dump(ROOT/"train.jsonl",data),"rewritten_train":rewritten}
    modes={k:[] for k in ("linked","alternate","literal","novel_token")}
    for r in dev.values():
        anchor=descriptions(r["original"]).get((r["old"],r["new"]))
        if not anchor:
            continue
        modes["linked"].append(dict(r,prompt=prompt(r,anchor[0])))
        modes["alternate"].append(dict(r,prompt=prompt(r,anchor[1])))
        modes["literal"].append(r)
        modes["novel_token"].append(dict(r,prompt=prompt(r,phrasing2(r))))
    out.update({k:dump(ROOT/(k+".jsonl"),v) for k,v in modes.items()})
    out["sources"]=len({r["source"] for r in modes["linked"]})
    (ROOT/"manifest.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))


if __name__=="__main__":
    main()
