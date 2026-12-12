"""Inject known irrelevant English prose without changing code tasks or targets."""
import hashlib
import json
from pathlib import Path

from benchmark.evaluate import read_jsonl
from broad_edit_action.actions import apply


HERE=Path("importance_mask")
INPUT=Path("linked_edits/cache/train.jsonl")
NOTES=(
    "The team posts general planning notes in a separate workspace. Routine meetings cover coordination and documentation.",
    "This background records conversation about release communication, feedback categories, and meeting schedules.",
    "Community updates are collected every month. The maintenance discussion covers presentation ideas and shared reading.",
    "The project has an internal note on authorship and ways to organize discussion. This paragraph provides background only.",
    "There is a separate summary of meeting topics and stakeholder communication. No action arises from that summary.",
)
UNSEEN=(
    "A public overview discussed publication timelines and the history of the working group. "
    "Some participants wanted clearer navigation on the information page. "
    "The steering committee recorded the conversation without requesting any changes here."
)


def framed(prompt,note,before):
    source, request=prompt.rsplit("\n# ",1)
    if before:
        return source+"\n# Background: "+note+" Requested edit: "+request
    return source+"\n# Requested edit: "+request+" Background: "+note


def main():
    dataset=read_jsonl(INPUT)
    if {r["split"] for r in dataset.values()}!={"train"}:
        raise ValueError("Only training prompts can be augmented")
    frozen=json.loads(Path("linked_edits/frozen-data.json").read_text())
    sha=hashlib.sha256(INPUT.read_bytes()).hexdigest()
    if frozen["train"]["sha256"]!=sha:
        raise ValueError("Run on the pinned role-linked train rows")
    out=[]
    changed=0
    for uid,row in dataset.items():
        key=hashlib.sha256(("summary-noise-v1:"+uid).encode()).digest()
        if key[0]<56:
            length=(1,2,4,6)[key[1]%4]
            notes=" ".join(NOTES[(key[2]+j)%len(NOTES)] for j in range(length))
            new=framed(row["prompt"],notes,key[3]%2==0)
            if apply(new,row["code"])!=apply(row["prompt"],row["code"]):
                raise ValueError(f"{uid}: changed source meaning")
            changed+=1
            row=dict(row,prompt=new)
        out.append(row)
    data="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in out).encode()
    cache=HERE/"cache"
    cache.mkdir(exist_ok=True,parents=True)
    (cache/"train.jsonl").write_bytes(data)
    ck=dict(source_sha256=sha,train_sha256=hashlib.sha256(data).hexdigest(),
            rows=len(out),with_background=changed)
    (cache/"manifest.json").write_text(json.dumps(ck,indent=2)+"\n")
    print(json.dumps(ck,indent=2),end="\n")


if __name__=="__main__":
    main()
