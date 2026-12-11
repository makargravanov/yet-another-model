"""One round of feedback from public cases; score only disjoint private cases."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark.guard import Interpreter, Limit, Rejected, prepare
from benchmark.evaluate import same_value


def read(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def check_public(code, cases, entry):
    try:
        fn=prepare(code,entry)
    except (SyntaxError, ValueError, RecursionError, OverflowError, TypeError):
        return "The candidate is not a valid supported Python function. Check the signature and syntax."
    for case in cases:
        args,expected=case["args"],case["expected"]
        try:
            actual=Interpreter(fn,args).run()
        except (Limit,Rejected,RecursionError,ArithmeticError,LookupError,TypeError,ValueError):
            return f"The candidate could not return a result for the public inputs {args!r}."
        if not same_value(actual,expected):
            return f"For the public inputs {args!r}, it returned {actual!r}; the expected result was {expected!r}."
    return None


def prompt(row, buggy, message):
    # A row derived from prepare_repair carries a deliberately buggy program in
    # its original prompt. Strip that single known suffix, not arbitrary text.
    source=row["prompt"]
    if row.get("buggy") and source.endswith(row["buggy"]):
        source=source[:-len(row["buggy"])].rsplit("\nThis implementation is wrong",1)[0]
    return (source.rstrip()+"\n\nIncorrect candidate:\n"+buggy.rstrip()+
            "\n\nFeedback: "+message+"\nReturn the full corrected Python function.")


def derive(rows,predictions,public_size,only_failing):
    targets,requests,retain=[],[],[]
    for row in rows:
        cases=row["cases"]
        if len(cases)<=public_size:
            continue
        if predictions is None:
            code=row["buggy"]
        else:
            code=predictions.get(row["id"],"")
        message=check_public(code,cases[:public_size],row.get("entry_point","solve"))
        if message is None and only_failing:
            continue
        private=dict(row,cases=cases[public_size:])
        targets.append(private)
        if message is None:
            retain.append(dict(id=row["id"],code=code))
        else:
            requests.append(dict(private,prompt=prompt(row,code,message),feedback=message))
    return targets,requests,retain


def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text("".join(json.dumps(x,ensure_ascii=True)+"\n" for x in rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--public-size",type=int,default=4)
    parser.add_argument("--predictions",type=Path,
                        help="raw first-attempt predictions; omit for supervised repair rows with buggy field")
    args=parser.parse_args()
    if args.public_size<1:
        raise ValueError("use at least one public case")
    raw=({r["id"]:r["code"] for r in read(args.predictions)} if args.predictions else None)
    targets,requests,retain=derive(read(args.input),raw,args.public_size,raw is None)
    write(args.out/"tasks-private.jsonl",targets)
    write(args.out/"feedback.jsonl",requests)
    write(args.out/"unchanged.jsonl",retain)
    print(json.dumps(dict(total=len(targets),feedback=len(requests),unchanged=len(retain),
                          public_size=args.public_size)))


if __name__=="__main__":
    main()
