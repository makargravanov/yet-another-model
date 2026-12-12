"""Show a proposed one-token Python edit without modifying or executing source."""
from argparse import ArgumentParser
import difflib
from pathlib import Path
import sys
import tokenize

import torch

from architecture.generate import load
from benchmark.guard import Limit, Rejected, prepare
from broad_edit_action.actions import apply
from broad_edit_action.constrained import rank


def request_prompt(source, instruction):
    """Use the same visible Code + English format as training."""
    if not instruction.strip() or len(instruction) > 400:
        raise ValueError("Provide a short single edit request")
    source = source.rstrip()+"\n"
    prepare(source)
    parts = " ".join(instruction.split()).rstrip(".")
    return source+"\n# "+parts+". Return the full function."


def proposed_diff(source, revised, name):
    return "".join(difflib.unified_diff(
        source.splitlines(keepends=True), revised.splitlines(keepends=True),
        fromfile=name, tofile=name+" (proposed)"
    ))


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",required=True,type=Path,help="Local patch-action checkpoint")
    parser.add_argument("--source",required=True,type=Path,help="A standalone bounded Python function named solve")
    parser.add_argument("--request",required=True,help="The requested one-token change in English")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.source.stat().st_size>2048:
        parser.error("The source exceeds the lab interpreter's size budget")
    original=args.source.read_text(encoding="utf-8").rstrip()+"\n"
    try:
        prompt=request_prompt(original,args.request)
        model,vocab,_=load(args.checkpoint)
        action,count=rank(model,vocab,prompt)
        result=apply(prompt,action)
    except (SyntaxError,Limit,Rejected,ValueError,TypeError,tokenize.TokenError) as err:
        parser.exit(2,f"Cannot propose an edit ({type(err).__name__}).\n")
    if not result:
        parser.exit(1,"No legal one-token patch available. No file was changed.\n")
    sys.stderr.write(f"Unverified model suggestion: {action.strip()} ({count} source-legal candidates). No code executed.\n")
    print(proposed_diff(original,result,args.source.name),end="")


if __name__=="__main__":
    main()
