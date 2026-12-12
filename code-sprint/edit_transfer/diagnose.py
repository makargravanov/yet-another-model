"""Post-hoc uniform-candidate reference; probes never choose a model prediction."""
from collections import Counter
import json
from pathlib import Path

from benchmark.evaluate import evaluate
from broad_edit_action.actions import apply
from broad_edit_action.constrained import candidates
from edit_transfer.run import fixtures


def audit(rows):
    by_family = {}
    histogram = Counter()
    ambiguous = 0
    for family, prompts, _, _, probes in rows:
        prompt = prompts["natural"]
        pool = candidates(prompt)
        if not pool:
            raise ValueError(f"{family}: expected at least the valid edit")
        counts = len(pool)
        passing = sum(evaluate(apply(prompt, p), probes)["passed"] for p in pool)
        if not passing:
            raise ValueError(f"{family}: edit reference missing from candidate set")
        histogram[counts] += 1
        ambiguous += passing > 1
        by_family.setdefault(family, []).append(passing / counts)
    return {
        "n": len(rows),
        "candidate_count_histogram": dict(sorted(histogram.items())),
        "more_than_one_passing_candidate": ambiguous,
        "uniform_expected_edits_passing": round(sum(sum(p) for p in by_family.values()), 6),
        "uniform_expected_families_passing_both": round(sum(p*q for p,q in by_family.values()), 6),
    }


if __name__ == "__main__":
    result = audit(fixtures())
    out = json.dumps(result, indent=2) + "\n"
    Path("edit_transfer/diagnostic.json").write_text(out)
    print(out, end="")
