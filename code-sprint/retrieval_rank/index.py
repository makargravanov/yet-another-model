"""Exact top-k of the repository's existing natural_mix.retrieval comparator."""
from collections import defaultdict
import hashlib
from heapq import nsmallest
from pathlib import Path

from benchmark.evaluate import read_jsonl
from natural_mix.retrieval import cosine, prompt_features, vector, weight

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
CACHE = HERE / "runs"
TRAIN = LAB / "benchmark/cache/oci_extended/broad-filtered.jsonl"
TRAIN_SHA = "ba5f26861af6592075e8137a5d9ca25e18b8561ed68b5a972b9a6be6e1da18ed"
K = 10


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def training():
    if digest(TRAIN) != TRAIN_SHA:
        raise ValueError("Expected the pinned strict 2707-function training file")
    records = read_jsonl(TRAIN)
    if len(records) != 2707 or any(row["split"] != "train" for row in records.values()):
        raise ValueError("Training data only")
    return records


def public(rows):
    """Explicit allow-list; neither cases nor metadata enter retrieval."""
    return {uid:dict(id=uid, prompt=r["prompt"], code=r["code"]) for uid, r in rows.items()}


class Index:
    """Same ordering of floating-point dot products and tie-breaks as the baseline."""

    def __init__(self, examples):
        raw = [(uid, *prompt_features(row)) for uid, row in examples.items()]
        self.idf = [weight([f[i] for _, _, f in raw]) for i in range(2)]
        self.groups = defaultdict(list)
        for uid, arity, features in raw:
            w, c = self._vector(features)
            self.groups[arity].append((uid, w, c))

    def _vector(self, features):
        return [vector(f, w) for f, w in zip(features, self.idf)]

    def top(self, text, *, exclude=None, k=K):
        arity, features = prompt_features({"id": "public", "prompt": text})
        query, char = self._vector(features)
        def candidates():
            for uid, terms, trigrams in self.groups.get(arity, ()):
                if uid == exclude:
                    continue
                tw = cosine(terms, query)
                tc = cosine(trigrams, char)
                yield dict(id=uid, tfidf=0.65*tw + 0.35*tc, word=tw, char=tc)
        return nsmallest(k, candidates(), key=lambda c: (-c["tfidf"], c["id"]))

