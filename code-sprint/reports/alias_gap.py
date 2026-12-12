"""Small necessary-context contrast: swap aliases, keep the visible request fixed."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re

import torch

from architecture.common import encode_source, fingerprint
from architecture.generate import load
from benchmark.evaluate import evaluate
from benchmark.guard import Interpreter, prepare
from broad_edit_action.actions import apply,build_action
from broad_edit_action.constrained import rank


SUITE = (
    ("""def solve(items, bottom, ceiling):
    return [value for value in items if value >= bottom and value <= ceiling]
""", ("bottom","ceiling"), [([1,2,3],1,3),([2,3],2,3),([0,5,12],5,12),([0,1],2,3)]),
    ("""def solve(day, opening, closing):
    return day >= opening and day <= closing
""", ("opening","closing"), [(2,2,5),(5,2,5),(3,2,5),(9,2,5)]),
    ("""def solve(amount, minimum, limit):
    left = amount >= minimum
    right = amount <= limit
    return (left, right)
""", ("minimum","limit"), [(3,3,7),(7,3,7),(5,3,7),(9,3,7)]),
    ("""def solve(counts, floor, cap):
    total = 0
    for qty in counts:
        if qty >= floor and qty <= cap:
            total += qty
    return total
""", ("floor","cap"), [([1,4,8],1,8),([4,8],4,8),([1,4,8],4,8),([],1,5)]),
    ("""def solve(bids, reserve, budget):
    selected = [bid for bid in bids if bid >= reserve and bid <= budget]
    return len(selected)
""", ("reserve","budget"), [([3,5,8],3,8),([3,8],3,8),([8],3,8),([1],3,8)]),
    ("""def solve(stock, buffer, safe):
    if stock >= buffer and stock <= safe:
        return 'ready'
    return 'hold'
""", ("buffer","safe"), [(5,5,9),(9,5,9),(1,5,9),(6,5,9)]),
)
GUIDE=("The release discussion includes dates, communication preferences, and the organization "
       "of previous meeting minutes. This background is not a request about the code. ")
LEGEND=re.compile(r"Glossary: alder means `([a-z]+)` and birch means `([a-z]+)`\.")
ASK="For the test involving `alder`, exclude the boundary case. Return the full function."


def fixtures():
    suite=[]
    for i,(code,names,arguments) in enumerate(SUITE):
        output=[]
        for old,new in ((">=",">"),("<=","<")):
            reference=code.replace(" "+old+" "," "+new+" ",1)
            assert apply(code+"\n# test",build_action(old,new))==reference
            fn=prepare(reference)
            tests=[dict(args=list(a),expected=Interpreter(fn,list(a)).run()) for a in arguments]
            output.append((reference,tests))
        for j in (0,1):
            _,tests=output[j]
            if evaluate(code,tests)["passed"] or evaluate(output[1-j][0],tests)["passed"]:
                raise ValueError(f"{i}: pair does not force the glossary decision")
            first,second=names[j],names[1-j]
            legend=f"Glossary: alder means `{first}` and birch means `{second}`."
            suite.append((i,j,code,legend,tests))
    return suite


def expand(prompt):
    source, request=prompt.rsplit("\n# ",1)
    definitions=list(LEGEND.finditer(request))
    if len(definitions)!=1 or request.count("Requested edit: ")!=1:
        raise ValueError("This controlled router accepts one explicit glossary and request")
    a,b=definitions[0].groups()
    task=request.split("Requested edit: ",1)[1]
    return source+"\n# "+task.replace("`alder`",f"`{a}`").replace("`birch`",f"`{b}`")


def measure(model,vocab,suite,mode):
    solved={}
    spans=[]
    for i,j,code,legend,tests in suite:
        long=mode!="near"
        prompt=code+"\n# "+legend+" "+(GUIDE*5 if long else "")+"Requested edit: "+ASK
        if mode=="long_expand":
            prompt=expand(prompt)
        n=encode_source(vocab,prompt,vocab.bindings(prompt)).numel()
        if n>2048: raise ValueError("Probe exceeds the model limit")
        spans.append(n)
        action,_=rank(model,vocab,prompt)
        result=apply(prompt,action)
        solved[i,j]=evaluate(result,tests)["passed"]
    return dict(passed=sum(solved.values()),both=sum(solved[i,0] and solved[i,1] for i in range(len(SUITE))),
                n=len(solved),min_tokens=min(spans),max_tokens=max(spans))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("reports/alias-gap.json"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    suite=fixtures()
    result={}
    for a in ("stencil","rotary"):
        for s in (17,83):
            name=f"{a}-{s}"
            path=Path("linked_edits/runs")/name/"last.pt"
            model,vocab,meta=load(path)
            if meta["step"]!=1800: raise ValueError("Use the existing final linked model")
            result[name]=dict(checkpoint=fingerprint(path),
                              outcomes={k:measure(model,vocab,suite,k) for k in ("near","long","long_expand")})
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    for k,v in result.items():
        print(k,v["outcomes"])


if __name__=="__main__":
    main()
