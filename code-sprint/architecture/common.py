"""Shared serialization and batching. No execution of generated solutions."""
import hashlib
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from .lex import BOS, EOS, PAD


def rows(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode_prompt(vocab, text, bindings=None):
    return torch.tensor([BOS, *vocab.encode(text, bindings), EOS], dtype=torch.long)


def encode_source(vocab, text, bindings=None):
    return torch.tensor([BOS, *vocab.encode_source(text, bindings), EOS], dtype=torch.long)


def encode_pair(vocab, row):
    bindings = vocab.bindings(row["prompt"])
    return encode_source(vocab, row["prompt"], bindings), encode_prompt(vocab, row["code"], bindings)


def batch(pairs):
    prompts, codes = zip(*pairs)
    return (pad_sequence(prompts, batch_first=True, padding_value=PAD),
            pad_sequence(codes, batch_first=True, padding_value=PAD))


def shuffled_batches(pairs, size, rng, perturb=None):
    """Shuffle each epoch then bucket by length locally, with no row discarded."""
    order = list(range(len(pairs)))
    while True:
        rng.shuffle(order)
        for start in range(0, len(order), 16 * size):
            pool = order[start:start + size * 16]
            pool.sort(key=lambda i: sum(len(x) for x in pairs[i]))
            buckets = [pool[j:j + size] for j in range(0, len(pool), size)]
            rng.shuffle(buckets)
            for bucket in buckets:
                group = [pairs[i] for i in bucket]
                if perturb is not None:
                    group = [(perturb(x), y) for x, y in group]
                yield batch(group)


def continuation_batches(vocab, corpus, size, rng, window=48):
    """Random contiguous prefix → continuation windows from unlabelled rows.

    The loss omits the artificial end boundary of a cropped continuation.
    """
    sequences = [vocab.encode(row["text"]) for row in corpus if row["text"]]
    sequences = [seq for seq in sequences if len(seq) > 1]
    if not sequences:
        raise ValueError("No usable pretraining text")
    while True:
        pairs = []
        for _ in range(size):
            seq = rng.choice(sequences)
            half = min(len(seq) // 2, window)
            start = rng.randrange(len(seq) - 2 * half + 1)
            mid = start + half
            pairs.append((torch.tensor([BOS, *seq[start:mid], EOS]),
                          torch.tensor([BOS, *seq[mid:mid + half]])))
        yield batch(pairs)
