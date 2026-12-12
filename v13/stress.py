"""Out-of-template inputs. Reuse the same held-out pairs and vary only the indicated feature."""

import argparse
import json
import random
import re
from pathlib import Path

import torch

from learn import load
from mixed import NAMES, PEOPLE
from tasks import measure, test_groups


def replace(group, old, new):
    rename = dict(zip(old, new, strict=True))

    def swap(text):
        return re.sub(r"\w+", lambda m: rename.get(m[0], m[0]), text)

    return [(swap(f), swap(q), a) for f, q, a in group]


def variants():
    regular = test_groups()
    code = regular["code_2"]
    story = regular["story_2"]
    rng = random.Random(12493)
    result = {
        "code_compact": [[(f.replace(" = ", "="), q, a) for f, q, a in g] for g in code],
        "code_renamed": [replace(g, NAMES, "cdejloqs") for g in code],
        "story_renamed": [
            replace(
                g,
                PEOPLE,
                [
                    "Яны",
                    "Маши",
                    "Ромы",
                    "Жени",
                    "Даши",
                    "Гали",
                    "Феди",
                    "Лизы",
                    "Инны",
                    "Вали",
                    "Дани",
                    "Марины",
                ],
            )
            for g in story
        ],
        "story_rephrase": [[(f, q.replace("Кто у", "Кто есть у"), a) for f, q, a in g] for g in story],
        "copy_and_reassign": [],
    }
    for g in code:
        source, _, answer = g[0]
        other = g[1][-1]
        a, b = [line[0] for line in source.splitlines()]
        temp = rng.choice([name for name in NAMES if name not in (a, b)])
        src = f"{a} = {answer.strip()}\n{temp} = {a}\n{a} = {other.strip()}\n"
        result["copy_and_reassign"].append(
            [(src, f"print({a})\n", other), (src, f"print({temp})\n", answer)]
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths", type=Path, nargs="+")
    torch.set_num_threads(1)
    groups = variants()
    scores = {}
    for path in p.parse_args().paths:
        net, abc = load(path)
        scores[path.stem] = {k: measure(net, abc, g) for k, g in groups.items()}
        print(path.stem, {k: r["correct"] for k, r in scores[path.stem].items()}, flush=True)
    Path("stress.json").write_text(json.dumps(scores, indent=2, ensure_ascii=False) + "\n")
