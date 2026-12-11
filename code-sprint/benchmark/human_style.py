"""Independent, hand-specified English utility audit. Never use for training or selection.

This is a small synthetic audit authored for the sprint, *not* an independent
human-written corpus, HumanEval, or a claim of coverage of general Python.
Only prompt and callable signature belong in generation inputs. Each expected
output below is a literal, not the result of running the reference program.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from textwrap import indent, dedent

from .evaluate import evaluate, read_jsonl

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmark" / "cache" / "human-style.jsonl"
VERSION = "utility-audit-v1"


def task(signature, request, body, *checks):
    code = "def " + signature + ":\n" + indent(dedent(body).strip(), "    ")
    prompt = request + "\nPython signature: " + signature
    uid = hashlib.sha256((VERSION + ":" + prompt).encode()).hexdigest()[:16]
    return dict(id=uid, family="utility_audit", split="external", audit_only=True,
                prompt=prompt, code=code, entry_point="solve",
                cases=[dict(args=args, expected=expected) for args, expected in checks])


TASKS = (
    task("solve(label)",
         "Search labels should ignore case and messy whitespace. Return a lowercase version "
         "with no surrounding whitespace and just one space between words.",
         'return " ".join(label.lower().split())',
         (["  North   ENTRANCE "], "north entrance"), ([""], ""), ([" \t \n"], ""),
         (["B2B"], "b2b"), (["Open\tToday\nNOW"], "open today now"),
         (["  tea,   Coffee!"], "tea, coffee!")),

    task("solve(filename)",
         "Extract a file extension from a bare filename, lowercased and without the dot. "
         "Only the last dot counts. Return an empty string if it is missing, first or last.",
         """
         if "." not in filename[1:]:
             return ""
         return filename.split(".")[-1].lower()
         """,
         (["README"], ""), ([".env"], ""), ([".config.JSON"], "json"),
         (["draft.TXT"], "txt"), (["archive.tar.GZ"], "gz"), (["thing."], ""),
         ([""], ""), (["a..b"], "b")),

    task("solve(text)",
         "Does the supplied ASCII text read the same backwards? Compare only letters and "
         "digits, ignoring letter case. An empty comparison counts as a match.",
         """
         key = "".join([c.lower() for c in text if c.isalnum()])
         return key == key[::-1]
         """,
         (["Aa"], True), (["..."], True), ([""], True), (["A-b-b-A!"], True),
         (["9 pool 9"], False), (["0xX0"], True), (["A1B"], False)),

    task("solve(text)",
         "How many separate runs of vowels occur in this English text? Uppercase counts "
         "too. The vowels are a, e, i, o and u; any other character ends a run.",
         """
         count = 0
         inside = False
         for ch in text.lower():
             vowel = ch in "aeiou"
             if vowel and not inside:
                 count += 1
             inside = vowel
         return count
         """,
         ([""], 0), (["rhythm"], 0), (["QUEUE"], 1), (["oo-aa i"], 3),
         (["Abracadabra"], 5), (["AEIoU"], 1), (["a1e2ou"], 3)),

    task("solve(words)",
         "Our label picker needs the longest string from a list of words. Keep the earliest "
         "one on a tie. If there are no words, return the empty string.",
         """
         best = ""
         for word in words:
             if len(word) > len(best):
                 best = word
         return best
         """,
         ([[]], ""), ([[""]], ""), ([["red", "sky"]], "red"),
         ([["x", "East", "West", "a"]], "East"), ([["one", "four", "seven"]], "seven"),
         ([["a", ""]], "a")),

    task("solve(text, width)",
         'A display fits width characters, where width is at least 3. Leave text that fits '
         'alone. Otherwise shorten the end and include "..." inside the limit.',
         """
         if len(text) <= width:
             return text
         return text[:width - 3] + "..."
         """,
         (["abcdef", 5], "ab..."), (["abcdef", 6], "abcdef"), (["abcdef", 3], "..."),
         (["", 3], ""), (["xy", 9], "xy"), (["abc ", 3], "...")),

    task("solve(minutes)",
         "Convert an integer offset in minutes from midnight to a 24-hour HH:MM string. "
         "Offsets may be negative or span several days; discard whole days.",
         """
         time = minutes % 1440
         h = time // 60
         m = time % 60
         return str(h // 10) + str(h % 10) + ":" + str(m // 10) + str(m % 10)
         """,
         ([0], "00:00"), ([7], "00:07"), ([605], "10:05"), ([1440], "00:00"),
         ([-1], "23:59"), ([-75], "22:45"), ([2921], "00:41")),

    task("solve(text, fragment)",
         "Count occurrences of a case-sensitive fragment in some text. Include overlaps "
         "and report zero when the fragment is empty.",
         """
         if not fragment:
             return 0
         total = 0
         for i in range(len(text) - len(fragment) + 1):
             if text[i:i + len(fragment)] == fragment:
                 total += 1
         return total
         """,
         (["aaaa", "aa"], 3), (["banana", "ana"], 2), (["a", "aaa"], 0),
         (["", ""], 0), (["ABC", "abc"], 0), (["data", "data"], 1), (["abc", ""], 0)),

    task("solve(text)",
         "Check whether the round parentheses in the string are balanced and correctly "
         "nested. Ignore everything else. Return a boolean.",
         """
         depth = 0
         for c in text:
             if c == "(":
                 depth += 1
             if c == ")":
                 depth -= 1
             if depth < 0:
                 return False
         return depth == 0
         """,
         ([""], True), (["no brackets"], True), (["x(y(z))"], True),
         ([")("], False), (["(()"], False), (["(a))b("], False), (["()()"], True)),

    task("solve(readings)",
         "A sensor returns numeric readings in chronological order. Replace them with the "
         "change from each reading to the next (later minus earlier), keeping that order.",
         "return [readings[i] - readings[i - 1] for i in range(1, len(readings))]",
         ([[]], []), ([[8]], []), ([[1, 4, 3, 10]], [3, -1, 7]),
         ([[2, 2]], [0]), ([[-5, -2, -8]], [3, -6]), ([[2.25, 3.5, 0.5]], [1.25, -3.0])),

    task("solve(items, offset)",
         "Move the first offset items of a list to its end, wrapping as many times as "
         "needed. A negative offset rotates in the opposite direction. Return the new list.",
         """
         if not items:
             return []
         shift = offset % len(items)
         return items[shift:] + items[:shift]
         """,
         ([[], 4], []), ([[1, 2, 3], 1], [2, 3, 1]), ([[1, 2, 3], -1], [3, 1, 2]),
         ([["a", "b"], 4], ["a", "b"]), ([[1], -7], [1]), ([[0, 1, 2], 8], [2, 0, 1])),

    task("solve(scores)",
         "Find the runner-up score in a list of integers. Duplicate scores share a place. "
         "Return None when fewer than two distinct scores exist.",
         """
         unique = sorted(set(scores))
         if len(unique) < 2:
             return None
         return unique[-2]
         """,
         ([[]], None), ([[8]], None), ([[2, 2]], None), ([[9, 8, 9, 3]], 8),
         ([[-4, -7, -1]], -4), ([[0, 10]], 0), ([[5, 2, 2, 5]], 2)),

    task("solve(values)",
         "Measure the longest unbroken stretch of strictly increasing values. Count "
         "elements, not transitions, and return zero if there is no data.",
         """
         if not values:
             return 0
         run = 1
         best = 1
         for i in range(1, len(values)):
             if values[i] > values[i - 1]:
                 run += 1
             else:
                 run = 1
             best = max(best, run)
         return best
         """,
         ([[]], 0), ([[0]], 1), ([[5, 4, 3]], 1), ([[2, 2, 2]], 1),
         ([[1, 2, 2, 3, 4]], 3), ([[8, -2, 1, 3, 10, 4]], 4), ([[-2, 0, 1]], 3)),

    task("solve(events)",
         "Compress a log by replacing each block of identical consecutive entries with "
         "one copy. A later repeat after a different event is a new block.",
         "return [events[i] for i in range(len(events)) if i == 0 or events[i] != events[i - 1]]",
         ([[]], []), ([["x"]], ["x"]), ([[3, 3, 3]], [3]),
         ([["A", "A", "B", "A"]], ["A", "B", "A"]), ([[1, 2, 1]], [1, 2, 1]),
         ([["", "", "a", "", ""]], ["", "a", ""])),

    task("solve(left, right)",
         "Given two lists of string tags, how many distinct tags appear on both sides? "
         "Tags are case sensitive and repetitions do not change the count.",
         "return len(set([t for t in left if t in right]))",
         ([[], []], 0), ([["red"], []], 0), ([["A"], ["a"]], 0),
         ([["a", "a", "b"], ["b", "a", "a"]], 2), ([[""], [""]], 1),
         ([["b", "x", "q"], ["m", "q", "r"]], 1)),

    task("solve(weights, samples)",
         "Compute a weighted total by multiplying corresponding entries and adding those "
         "products. Discard any unmatched tail. With no pairs the result is 0.",
         """
         total = 0
         for i in range(min(len(weights), len(samples))):
             total += weights[i] * samples[i]
         return total
         """,
         ([[], []], 0), ([[5, 7], []], 0), ([[2, 3], [4, 1]], 11),
         ([[1, 2, 9], [-1, 7]], 13), ([[2], [4, 5, 6]], 8), ([[0.5, 1.5], [2, 3]], 5.5)),

    task("solve(changes, limit)",
         "Starting with a running total of zero, apply signed changes in order. Return "
         "the zero-based index of the first change that takes the total above limit. "
         "If it never does, return -1.",
         """
         total = 0
         for i in range(len(changes)):
             total += changes[i]
             if total > limit:
                 return i
         return -1
         """,
         ([[], 4], -1), ([[3], 3], -1), ([[4], 3], 0), ([[3, -2, 4], 3], 2),
         ([[2, 2, -10], 3], 1), ([[-3, 1, 2], 0], -1), ([[-2, 1], -2], 1)),

    task("solve(rows)",
         "A leaderboard contains [name, score] rows in arrival order. Return the name "
         "with the highest score, preferring the latest arrival on a tie. An empty "
         "board has no winner; return the empty string.",
         """
         if not rows:
             return ""
         best = rows[0]
         for row in rows:
             if row[1] >= best[1]:
                 best = row
         return best[0]
         """,
         ([[]], ""), ([[["A", -9]]], "A"), ([[["R", -3], ["B", -1]]], "B"),
         ([[["red", 5], ["blue", 5], ["green", 4]]], "blue"),
         ([[["Anna", 4], ["Bert", -9]]], "Anna"), ([[["L", 0], ["R", 0]]], "R")),

    task("solve(heights)",
         "Return the zero-based indices of all interior peaks in a list of heights. "
         "A peak is strictly higher than both immediate neighbours; plateaus don't count.",
         "return [i for i in range(1, len(heights) - 1) if heights[i - 1] < heights[i] > heights[i + 1]]",
         ([[]], []), ([[1, 4]], []), ([[1, 2, 1]], [1]), ([[0, 2, 2, 0]], []),
         ([[1, 7, 4, 9, 0]], [1, 3]), ([[-8, -3, -10]], [1]), ([[3, 2, 1]], [])),

    task("solve(table)",
         "Swap rows and columns of a rectangular list of lists. Produce a list of lists; "
         "if there are no rows or no columns the result is empty.",
         """
         if not table:
             return []
         return [[row[i] for row in table] for i in range(len(table[0]))]
         """,
         ([[]], []), ([[[], []]], []), ([[[8, 9]]], [[8], [9]]),
         ([[[1], [2], [3]]], [[1, 2, 3]]), ([[[1, 2], [3, 4]]], [[1, 3], [2, 4]]),
         ([[["a", "b", "c"], ["x", "y", "z"]]], [["a", "x"], ["b", "y"], ["c", "z"]])),

    task("solve(count, capacity)",
         "How many boxes are needed for count items if one box holds capacity items? "
         "Both inputs are integers; count is nonnegative and capacity is positive.",
         "return (count + capacity - 1) // capacity",
         ([0, 5], 0), ([1, 4], 1), ([8, 4], 2), ([9, 4], 3), ([7, 1], 7), ([991, 10], 100)),

    task("solve(a, b, c, d)",
         "Return the length of overlap between the time intervals [a,b) and [c,d). "
         "Endpoints are integers with a <= b and c <= d; touching alone gives zero.",
         "return max(0, min(b, d) - max(a, c))",
         ([0, 5, 3, 8], 2), ([0, 2, 2, 3], 0), ([3, 4, 1, 2], 0),
         ([-4, 6, -2, 5], 7), ([3, 3, 0, 7], 0), ([1, 4, 1, 4], 3), ([7, 10, 1, 8], 1)),

    task("solve(items, size)",
         "Split a list into consecutive batches of at most size items. Fill each batch "
         "before starting the next and keep any short final batch. Size is positive.",
         "return [items[i:i + size] for i in range(0, len(items), size)]",
         ([[], 2], []), ([[1], 5], [[1]]), ([[1, 2, 3, 4], 2], [[1, 2], [3, 4]]),
         ([[1, 2, 3, 4, 5], 2], [[1, 2], [3, 4], [5]]), ([["a", "b"], 1], [["a"], ["b"]]),
         ([[0, 0, 1], 3], [[0, 0, 1]])),

    task("solve(samples)",
         "Compute the numerical median, averaging the middle two entries for an even "
         "sample count. Return a float for every nonempty sample and None otherwise.",
         """
         if not samples:
             return None
         values = sorted(samples)
         n = len(values)
         return (values[(n - 1) // 2] + values[n // 2]) / 2
         """,
         ([[]], None), ([[4]], 4.0), ([[9, 1]], 5.0), ([[1, 7, 3]], 3.0),
         ([[4, 1, 2, 8]], 3.0), ([[-8, -1, -3, -5]], -4.0), ([[1, 2]], 1.5)),
)


def program_shape(code):
    """Ignore whitespace, function names and local identifiers in overlap checks."""
    tree = ast.parse(code)
    locals_ = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            node.name = "_fn"
        elif isinstance(node, ast.arg):
            locals_.setdefault(node.arg, f"v{len(locals_)}")
            node.arg = locals_[node.arg]
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            locals_.setdefault(node.id, f"v{len(locals_)}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            node.id = locals_.get(node.id, node.id)
    return ast.dump(tree)


def verify(rows, comparisons):
    prompts, shapes, ids = set(), set(), set()
    for row in rows:
        prompt, shape = row["prompt"].casefold(), program_shape(row["code"])
        if prompt in prompts or shape in shapes or row["id"] in ids:
            raise ValueError(f"duplicate audit item {row['id']}")
        prompts.add(prompt)
        shapes.add(shape)
        ids.add(row["id"])
        cases = row["cases"]
        if len({json.dumps(c["args"]) for c in cases}) < 6:
            raise ValueError("provide at least six distinct test inputs per task")
        result = evaluate(row["code"], cases, row["entry_point"])
        if not result["passed"]:
            bad = [i for i, c in enumerate(cases) if not evaluate(row["code"], [c])["passed"]]
            raise ValueError((row["prompt"], result, bad))
    checked = {}
    for path in comparisons:
        if not path.exists():
            continue
        records = read_jsonl(path)
        for record in records.values():
            if (record["id"] in ids or record["prompt"].casefold() in prompts
                    or program_shape(record["code"]) in shapes):
                raise ValueError(f"overlap with reference {record['id']} in {path.name}")
        checked[str(path.relative_to(ROOT))] = len(records)
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    comparisons = [ROOT / "benchmark" / subdir / f"{split}.jsonl"
                   for subdir in ("data", "rich/data") for split in ("train", "val", "test")]
    comparisons.append(ROOT / "external/cache/humaneval-literal-slice.jsonl")
    checked = verify(TASKS, comparisons)
    content = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in TASKS).encode()
    report = dict(version=VERSION, tasks=len(TASKS), audit_only=True,
                  cases=sum(len(r["cases"]) for r in TASKS), all_references_pass=True,
                  sha256=hashlib.sha256(content).hexdigest(),
                  reference_sets_checked=checked,
                  overlap_rule="No ID, casefolded prompt or local-identifier-normalized AST overlap; "
                               "not a claim of semantic novelty.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(content)
    manifest = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.out.with_suffix(".manifest.json").write_text(manifest, encoding="utf-8")
    print(manifest, end="")


if __name__ == "__main__":
    main()
