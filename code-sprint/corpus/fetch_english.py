"""Fetch a small, pinned English/Python corpus locally. Never imports source files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import random
import unicodedata
from urllib.request import Request, urlopen

PYTHON = "0fb18b02c8ad56299d6a2910be0bab8ad601ef24"
ALGORITHMS = "9059f70e80e3be3c987b9e7c20d63f5053b0d440"
TUTORIAL = (
    "introduction.rst", "controlflow.rst", "datastructures.rst", "classes.rst",
    "errors.rst", "modules.rst", "inputoutput.rst", "stdlib.rst", "stdlib2.rst",
)
CODE = (
    "sorts/insertion_sort.py", "sorts/selection_sort.py", "sorts/bubble_sort.py",
    "sorts/merge_sort.py", "sorts/quick_sort.py", "sorts/cocktail_shaker_sort.py",
    "searches/binary_search.py", "searches/linear_search.py",
    "maths/euclidean_distance.py", "maths/extended_euclidean_algorithm.py",
    "maths/trapezoidal_rule.py", "maths/polynomials/single_indeterminate_operations.py",
)


def rows():
    yield from (("python/cpython", PYTHON, f"Doc/tutorial/{p}", "prose", "PSF-2.0") for p in TUTORIAL)
    yield from (("TheAlgorithms/Python", ALGORITHMS, p, "code", "MIT") for p in CODE)


def fetch(key):
    repo, rev, path, kind, license_name = key
    url = f"https://raw.githubusercontent.com/{repo}/{rev}/{path}"
    request = Request(url, headers={"User-Agent": "yam-code-sprint-corpus"})
    with urlopen(request, timeout=20) as response:
        raw = response.read(150_001)
    if len(raw) > 150_000:
        raise ValueError(f"{path} oversized")
    value = unicodedata.normalize("NFKC", raw.decode("utf-8"))
    value = value.translate(str.maketrans({"‘":"'","’":"'","“":'"',"”":'"',"–":"-","—":"-","…":"..."}))
    value = value.encode("ascii", "ignore").decode("ascii")
    if kind == "prose":
        kept = []
        for line in value.splitlines():
            if line.startswith(".. ") or re.fullmatch(r"[=\-~^*]{3,}", line.strip()):
                continue
            kept.append(line)
        value = "\n".join(kept)
    return dict(text=value.strip()+"\n", source=url, kind=kind, license=license_name,
                source_sha256=hashlib.sha256(raw).hexdigest())


def segments(row, limit=1200):
    """Split at line boundaries; keep indentation and don't join sources."""
    start, value = 0, row["text"]
    while start < len(value):
        end = min(start + limit, len(value))
        if end < len(value):
            boundary = value.rfind("\n", start + limit//2, end)
            if boundary >= 0:
                end = boundary + 1
        segment = value[start:end]
        if len(segment.strip()) >= 80:
            yield {**row, "text": segment, "offset": start}
        start = end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("corpus/cache"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    records, failures = [], []
    keys = list(rows())
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = [pool.submit(fetch, key) for key in keys]
        for k, job in zip(keys, jobs):
            try:
                records.append(job.result())
            except Exception as e:
                failures.append((k[2], str(e)))
    if not any(r["kind"] == "code" for r in records) or not any(r["kind"] == "prose" for r in records):
        raise SystemExit(f"missing one source: {failures}")
    payload = [s for row in records for s in segments(row)]
    raw = "".join(json.dumps(x, ensure_ascii=True) + "\n" for x in payload).encode()
    (args.out / "pretrain.jsonl").write_bytes(raw)
    rng = random.Random(44)
    prose = [x for x in payload if x["kind"] == "prose"]
    code = [x for x in payload if x["kind"] == "code"]
    rng.shuffle(prose)
    rng.shuffle(code)
    balanced = [v for i, x in enumerate(prose) for v in (x, code[i % len(code)])]
    balanced_raw = "".join(json.dumps(x, ensure_ascii=True) + "\n" for x in balanced).encode()
    (args.out / "pretrain-balanced.jsonl").write_bytes(balanced_raw)
    metadata = dict(
        balanced_dataset_sha256=hashlib.sha256(balanced_raw).hexdigest(),
        dataset_sha256=hashlib.sha256(raw).hexdigest(), records=len(payload),
        chars_by_kind={k: sum(len(r["text"]) for r in payload if r["kind"] == k)
                       for k in ("prose", "code")},
        sources=[{k: v for k, v in x.items() if k != "text"} for x in records],
        failures=failures,
    )
    (args.out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({k:v for k,v in metadata.items() if k!="sources"}, indent=2))


if __name__ == "__main__":
    main()
