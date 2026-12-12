"""Hand-specified questions and literal answers. No model-generated completions."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from textwrap import dedent, indent


@dataclass(frozen=True)
class Task:
    name: str
    params: str
    request: str
    body: str
    checks: list
    pair: str = ""

    def row(self, family):
        signature = f"solve({self.params})"
        code = f"def {signature}:\n" + indent(dedent(self.body).strip(), "    ")
        prompt = f"Implement the Python function {signature}.\n{self.request}"
        cases = [dict(args=list(check[:-1]), expected=check[-1]) for check in self.checks]
        uid = hashlib.sha256(("work-v1:" + self.name).encode()).hexdigest()[:16]
        return dict(id="work/" + uid, entry_point="solve", prompt=prompt,
                    code=code, cases=cases, family=family, split="external",
                    group=self.pair or uid, paired=bool(self.pair),
                    challenge="paired" if self.pair else "single")


def column(checks, side):
    """Both variants use the exact same inputs and separate literal answer columns."""
    if side not in (0, 1):
        raise ValueError("Invalid pair side")
    return [(*c[:-2], c[-2 + side]) for c in checks]
