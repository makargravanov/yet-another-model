"""Fetch pinned primary texts and extract body paragraphs. No XML enters the LM."""

import concurrent.futures
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

REV = "91b92a6b6fe77abbf2302e5654c02dc27ecfdb54"
BASE = f"https://raw.githubusercontent.com/tolstoydigital/TEI/{REV}/texts/works/"
DATA = Path("data")
SKIP = {"note", "ref", "pb", "figure", "metamark", "graphic", "sic", "orig", "img"}


def plain(node):
    if node.tag.split("}")[-1] in SKIP:
        return ""
    return (node.text or "") + "".join(plain(child) + (child.tail or "") for child in node)


def paragraphs(node):
    tag = node.tag.split("}")[-1]
    if tag in SKIP:
        return
    if tag == "p":
        s = " ".join(plain(node).split())
        s = re.sub(r" +([,.;:!?»)])", r"\1", s)
        s = re.sub(r"([«(]) +", r"\1", s)
        if re.search("[А-Яа-яЁё]", s):
            yield s
        return
    for child in node:
        yield from paragraphs(child)


def fetch(book):
    src = DATA / book["file"]
    if src.exists():
        data = src.read_bytes()
    else:
        data = subprocess.check_output(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "90", BASE + src.name]
        )
    if hashlib.sha256(data).hexdigest() != book["sha256"]:
        raise ValueError(f"Hash mismatch: {src}")
    if not src.exists():
        src.write_bytes(data)
    body = ET.fromstring(data).find(".//{*}body")
    text = "\n".join(paragraphs(body))
    (DATA / (src.stem + ".txt")).write_text(text, encoding="utf-8")
    return {
        "name": book["name"],
        "split": book["split"],
        "chars": len(text),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        stats = list(pool.map(fetch, json.loads(Path("books.json").read_text())))
    for split in ("train", "dev", "test"):
        print(split, sum(b["chars"] for b in stats if b["split"] == split))
    Path("corpus.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
