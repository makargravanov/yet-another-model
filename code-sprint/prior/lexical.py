"""Train-only warm start for a tied English/code embedding.

Does not add a parameter, a prompt parser, or a generation-time score. Only
English words absent from code can rotate. The vocabulary and training rows
must be the same ones given to the random-initialization control.
"""
import math
import random
from time import process_time

import torch
from torch.nn.functional import normalize


def _presence(rows, width):
    """Binary token incidence; repeated punctuation does not count extra."""
    x = torch.zeros(len(rows), width)
    for i, ids in enumerate(rows):
        if ids:
            x[i, sorted(ids)] = 1
    return x


def _standardize(x):
    centered = x - x.mean(dim=0)
    return normalize(centered, dim=0)


def _coefficients(x, y):
    """Positive conditional association with a marginal support check.

    Correlation alone links almost any list-related word to almost every
    list-related operator. Ridge partials subtract the contribution already
    explained by other prompt words. A conservative cutoff keeps weak links
    at zero. Thresholds are heuristics, not statistical significance tests.
    """
    x, y = _standardize(x), _standardize(y)
    corr = x.T @ y
    gram = x.T @ x
    gram.diagonal().add_(0.1)
    weights = torch.linalg.solve(gram, corr)
    floor = max(0.20, min(0.35, 3 / math.sqrt(len(x))))
    return torch.where((corr > 0.20) & (weights > floor), weights, 0.0)


def _casing(tokens):
    # Combine evidence for capitalized/lowercase spellings. The rows themselves
    # remain distinct. We only change rows seen in prompts but not in code.
    first, canonical = {}, []
    for i, word in enumerate(tokens):
        key = word.casefold() if word and word.isalpha() else i
        canonical.append(first.setdefault(key, i))
    return canonical


def associations(vocab, training_rows):
    """Return prompt IDs, output IDs, and a compact positive ridge matrix."""
    prompts, codes = [], []
    for row in training_rows:
        if row.get("split", "train") != "train":
            raise ValueError("the lexical prior accepts training rows only")
        prompts.append(set(vocab.encode(row["prompt"])))
        codes.append(set(vocab.encode(row["code"])))

    if not prompts:
        return [], [], torch.empty(0, 0)
    tokens = vocab.tokens
    raw_prompt_ids = set().union(*prompts)
    canonical = _casing(tokens)
    folded = [{canonical[j] for j in prompt} for prompt in prompts]
    x, y = _presence(folded, len(tokens)), _presence(codes, len(tokens))
    nx, ny = x.sum(0), y.sum(0)
    # Include digits and shared tokens as controls but never rotate them.
    xs = [i for i, s in enumerate(tokens)
          if s and not s.isspace() and 5 <= nx[i] <= len(x) - 5]
    ys = [i for i, s in enumerate(tokens)
          if s and not s.isspace() and not s.isdigit() and 5 <= ny[i] <= len(y) - 5]
    if not xs or not ys:
        return [], [], torch.empty(0, 0)
    coeff = _coefficients(x[:, xs], y[:, ys])
    active = {i: r for r, i in enumerate(xs) if tokens[i].isalpha() and coeff[r].any()}
    source = [i for i in sorted(raw_prompt_ids) if not ny[i] and canonical[i] in active]
    rows = coeff[[active[canonical[i]] for i in source]]
    cols = torch.where(rows.any(0))[0].tolist()
    return source, [ys[c] for c in cols], rows[:, cols]


def _derange(ids):
    """Rewire destination IDs by one reproducible cycle, without RNG drift."""
    if len(ids) < 2:
        raise ValueError("shuffle control needs at least two associated code tokens")
    order = list(ids)
    random.Random(1729).shuffle(order)
    swap = dict(zip(order, order[1:] + order[:1]))
    return [swap[i] for i in ids]


@torch.no_grad()
def initialize(embedding, vocab, training_rows, mode="lexical", *, strength=0.80):
    """Called after normal initialization and before optimizer construction.

    'shuffled' preserves the sources, positive weights and rotation angles,
    but rewires their destinations to test whether the associations matter.
    """
    if mode not in {"lexical", "shuffled"} or not 0 <= strength <= 1:
        raise ValueError("expected lexical or shuffled, and strength in [0,1]")
    t0 = process_time()
    weight = embedding.weight
    if weight.shape[0] != len(vocab.tokens):
        raise ValueError("vocabulary does not match embedding")
    source, target, weights = associations(vocab, training_rows)
    changed = 0
    if source and strength:
        if mode == "shuffled":
            target = _derange(target)
        original = weight[source].float()
        unit = normalize(original, dim=-1)
        anchor = weights.to(weight.device) @ normalize(weight[target].float(), dim=-1)
        orth = anchor - (anchor * unit).sum(-1, keepdim=True) * unit
        valid = (orth.norm(dim=-1) > 1e-5) & (original.norm(dim=-1) > 1e-5)
        # Give marginal links less influence than clear associations.
        scale = (weights.amax(dim=1, keepdim=True) / 0.45).clamp(max=1)
        sine = strength * scale.to(weight.device)
        direction = (1 - sine.square()).sqrt() * unit + sine * normalize(orth, dim=-1)
        shifted = original.norm(dim=-1, keepdim=True) * direction
        weight[source] = torch.where(valid[:, None], shifted, original).to(weight.dtype)
        changed = int(valid.sum())
    return {
        "mode": mode,
        "strength": strength,
        "changed": changed,
        "targets": len(target),
        "links": int((weights > 0).sum()),
        "cpu_seconds": process_time() - t0,
    }
