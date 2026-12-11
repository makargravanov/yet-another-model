"""Generate optional, train-only structural supervision from reference ASTs.

At inference the model writes its own plan and code. Neither answers nor oracle
AST annotations are passed in the prompt. Scoring uses the normal guarded
evaluator and rejects missing output delimiters, with no candidate repair.
"""
import argparse
import ast
import json
from pathlib import Path
import re

OPERATIONS = {
    ast.Add:"add", ast.Sub:"subtract", ast.Mult:"multiply", ast.FloorDiv:"floor-divide",
    ast.Mod:"modulo", ast.Pow:"power", ast.Div:"divide", ast.Eq:"equal", ast.NotEq:"different",
    ast.Gt:"larger", ast.GtE:"at-least", ast.Lt:"smaller", ast.LtE:"at-most",
    ast.And:"and", ast.Or:"or", ast.USub:"negate", ast.Not:"not",
}
INSTRUCTION = "\nWrite a short PLAN line, then CODE on a line by itself, then the full Python function."


def describe(node):
    if isinstance(node, ast.BinOp):
        side = ("constant-first" if isinstance(node.left, ast.Constant)
                else "constant-second" if isinstance(node.right, ast.Constant) else "")
        return " ".join(x for x in (OPERATIONS.get(type(node.op),"binary"),side) if x)
    if isinstance(node,ast.Call):
        if isinstance(node.func, ast.Name):
            return "call "+node.func.id
        if isinstance(node.func, ast.Attribute):
            return "method "+node.func.attr
    if isinstance(node,ast.Compare):
        return "compare " + " ".join(OPERATIONS.get(type(x),"condition") for x in node.ops)
    if isinstance(node,ast.UnaryOp):
        return OPERATIONS.get(type(node.op),"unary")
    if isinstance(node,ast.ListComp):
        return "map-and-filter" if any(g.ifs for g in node.generators) else "map"
    if isinstance(node,ast.Subscript):
        return "slice" if isinstance(node.slice,ast.Slice) else "index"
    return type(node).__name__.lower()


def sketch(code):
    module=ast.parse(code)
    parts=[]
    def visit_body(body):
        for st in body:
            if isinstance(st,ast.Assign):
                parts.append(describe(st.value))
            elif isinstance(st,ast.AugAssign):
                parts.append("update "+OPERATIONS.get(type(st.op),"binary"))
            elif isinstance(st,ast.For):
                parts.append("loop")
                visit_body(st.body)
                if st.orelse: visit_body(st.orelse)
                parts.append("end-loop")
            elif isinstance(st,ast.If):
                parts.append("if " + describe(st.test))
                visit_body(st.body)
                if st.orelse:
                    parts.append("else")
                    visit_body(st.orelse)
                parts.append("end-if")
            elif isinstance(st,ast.Return):
                parts.append("return" if isinstance(st.value,ast.Name)
                             else "return "+describe(st.value))
    for fn in module.body:
        if isinstance(fn,ast.FunctionDef):
            visit_body(fn.body)
    return "; ".join(parts) or "implement function"


def to_supervised(row):
    return dict(row, prompt=row["prompt"].rstrip()+INSTRUCTION,
                code="PLAN "+sketch(row["code"])+"\nCODE\n"+row["code"])


def extract_code(source):
    parts=re.split(r"^CODE[ \t]*\r?\n",source,flags=re.MULTILINE)
    if len(parts)!=2 or not parts[0].startswith("PLAN "):
        return ""
    return parts[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare","extract"))
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    records=[json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    if args.mode=="prepare":
        records=[to_supervised(r) for r in records]
    else:
        records=[dict(r,code=extract_code(r.get("code",""))) for r in records]
    args.output.write_text("".join(json.dumps(r,ensure_ascii=True)+"\n" for r in records))
    print(len(records))


if __name__=="__main__":
    main()
