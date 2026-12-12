"""Audit training-only lexical rotation before a broad-mixture transfer run."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import process_time

import torch

from architecture.common import rows, fingerprint
from architecture.lex import Vocabulary
from prior.lexical import associations

MIX = Path("broad_mix/cache/mixture")
BASELINE = Path("broad_mix/runs/rclock-w128-17")
STUDY = Path("prior/runs/broad")


def links(vocab, examples):
    src, dst, coeff = associations(vocab, examples)
    return {(src[r], dst[c]): round(float(coeff[r, c]), 6)
            for r, c in torch.nonzero(coeff).tolist()}


def support(vocab, examples, pairs):
    """Count distinct paired rows after applying the trainer's prompt bindings."""
    present = Counter()
    both = Counter()
    touched = set()
    source = set(i for i, _ in pairs)
    n = 0
    for row in examples:
        mapping = vocab.bindings(row["prompt"])
        query = set(vocab.encode_source(row["prompt"], mapping))
        code = set(vocab.encode(row["code"], mapping))
        selected = query & source
        touched.update(selected)
        n += bool(selected)
        present.update(selected)
        both.update((i, j) for i, j in pairs if i in selected and j in code)
    return dict(n=len(examples), touched_prompts=n, source_types=len(touched),
                observed_links=len(both), supported_by_five=sum(v >= 5 for v in both.values())), present, both


def preflight():
    start = process_time()
    torch.set_num_threads(1)
    cfg = json.loads((BASELINE / "config.json").read_text())
    hashes = {k: fingerprint(MIX / f"{stem}.jsonl") for k, stem in
              [("train", "mixed"), ("vocab_train", "vocab")]}
    if any(v != cfg["fingerprints"][k] for k, v in hashes.items()):
        raise ValueError("the training files differ from the primary control")
    train, lex = rows(MIX / "mixed.jsonl"), rows(MIX / "vocab.jsonl")
    if any(row.get("split") != "train" for row in train + lex):
        raise ValueError("only training data are permitted")
    vocab = Vocabulary.fit([row[key] for row in lex for key in ("prompt", "code")],
                           cfg["max_tokens"], symbols=cfg["symbols"], arg_slots=cfg["arg_slots"])
    natural = [row for row in lex if row["suite"] == "verified_natural"]
    synthetic = [row for row in train if row["suite"] != "verified_natural"]
    def keys(examples):
        return {(r["prompt"], r["code"]) for r in examples if r["suite"] == "verified_natural"}
    if keys(train) != keys(natural) or len(natural) != len(keys(natural)):
        raise ValueError("expected each distinct broad training example once")
    mixed_links = links(vocab, train)
    broad_links = links(vocab, natural)
    syn, syn_all, syn_both = support(vocab, synthetic, mixed_links)
    broad, nat_all, nat_both = support(vocab, natural, mixed_links)
    link_info = []
    for (i, j), coeff in sorted(mixed_links.items()):
        link_info.append(dict(word=vocab.tokens[i], target=vocab.tokens[j], weight=coeff,
                              broad_coefficient=broad_links.get((i, j), 0),
                              broad_source=nat_all[i], broad_pair=nat_both[i, j],
                              synthetic_source=syn_all[i], synthetic_pair=syn_both[i, j]))
    return dict(fingerprints=hashes, n_train=len(train), source_types=len({i for i, j in mixed_links}),
                target_types=len({j for i, j in mixed_links}), links=len(mixed_links),
                broad_only_links=len(broad_links), retained_broad_only=len(mixed_links.keys() & broad_links.keys()),
                broad=broad, synthetic=syn, details=link_info, audit_cpu_s=round(process_time()-start, 4))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("prior/broad/coverage.json"))
    args = parser.parse_args()
    audit = preflight()
    args.out.write_text(json.dumps(audit, indent=2) + "\n")
    print({k:v for k,v in audit.items() if k != "details"})
    print([(r["word"],r["target"],r["broad_pair"],r["synthetic_pair"]) for r in audit["details"][:30]])
