"""Read only {id, prompt} JSONL from stdin; write {id, code} JSONL to stdout."""
import argparse
import json
from pathlib import Path
import sys

import torch

from .index import CACHE
from .selector import Selector


def prompts(lines):
    seen = set()
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        if set(row) != {"id", "prompt"} or not isinstance(row["prompt"], str):
            raise ValueError("Provide only id and prompt; strip cases and metadata first")
        uid = row["id"]
        if type(uid) not in (str, int) or uid in seen:
            raise ValueError("Invalid or duplicate ID")
        seen.add(uid)
        yield uid, row["prompt"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CACHE / "rank.pt")
    args = parser.parse_args()
    torch.set_num_threads(1)
    selector = Selector.load(args.checkpoint)
    for uid, text in prompts(sys.stdin):
        print(json.dumps({"id":uid, "code":selector.choose(text)}))


if __name__ == "__main__":
    main()

