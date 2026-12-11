"""Causal span attention over the vicinity of the last matching lexical key."""
from pathlib import Path
import re
import sys

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(1, str(ROOT / "memory_followup"))
sys.path.insert(2, str(ROOT))
from memory import WordMemory  # noqa: E402
from models import Transformer  # noqa: E402


def trace(text):
    """Word boundary and index of previous exact occurrence (both 1-based)."""
    stops, previous, last = [], [], {}
    for match in re.finditer(r"\w+(?=\W)", text):
        key = match.group()
        stops.append(match.end() + 1)
        previous.append(last.get(key, 0))
        last[key] = len(stops)
    return stops, previous


class SpanReader(WordMemory):
    """Unchanged character GRU backbone; only the read rule differs."""
    def __init__(self, vocabulary, width=64, latent=16, radius=8):
        super().__init__(vocabulary, width)
        self.query = nn.Linear(2 * width, latent)
        self.feature = nn.Linear(2 * width + 3, latent)
        self.register_buffer("offsets", torch.arange(-radius, radius+1))

    def message(self, hidden, table, mode):
        stops, previous = table.unbind(1)
        batch, word = torch.where(previous > 0)
        anchor = previous[batch, word] - 1
        time = stops[batch, word] - 1
        # The fixed control uses the same delayed snapshots as 'later'
        # in memory_followup. No candidate can include the current word.
        delta = self.offsets if mode != "later" else hidden.new_tensor([1, 2, 4], dtype=torch.long)
        index = anchor[:, None] + delta
        valid = (index >= 0) & (index < word[:, None])
        if mode == "window":
            valid = valid & ((delta == 1) | (delta == 2) | (delta == 4))
        index = index.masked_fill(~valid, 0)
        words = F.pad(hidden, (0, 0, 1, 0))[torch.arange(len(hidden))[:, None], stops]
        values = words[batch[:, None], index]
        current = hidden[batch, time]
        if mode == "later":
            scores = self.mix(current)[:, 1:]
        elif mode == "uniform":
            scores = torch.zeros_like(index, dtype=hidden.dtype)
        else:
            # Closed interval from the matching key to candidate endpoint.
            # Prefix sums avoid a separate scan for each candidate span.
            left = torch.minimum(anchor[:, None], index)
            right = torch.maximum(anchor[:, None], index)
            prefix = F.pad(words.cumsum(1), (0, 0, 1, 0))
            region = prefix[batch[:, None], right+1] - prefix[batch[:, None], left]
            region = region / (right - left + 1).unsqueeze(-1)
            offset = delta.float() / self.offsets[-1]
            rel = torch.stack([offset.sign(), offset, offset.abs()], dim=-1)
            features = torch.cat([values, region, rel.expand(len(batch), -1, -1)], dim=-1)
            if mode == "timing":
                # Same offset range, query, anchor and values, no comparison
                # with the endpoint or interior in the routing network.
                features = torch.cat([torch.zeros_like(features[..., :-3]), features[..., -3:]], -1)
            key = self.feature(features).tanh()
            query = self.query(torch.cat([current, words[batch, anchor]], dim=-1))
            scores = (key * query.unsqueeze(1)).sum(-1)
        weights = scores.masked_fill(~valid, -1e9).softmax(-1) * valid
        read = (weights.unsqueeze(-1) * values).sum(1)
        result = torch.zeros_like(hidden)
        result[batch, time] = read
        return result

    def forward(self, tokens, table, mode):
        return super().forward(tokens, table, "gru" if mode == "no_read" else mode)


class AttentionControl(Transformer):
    def forward(self, tokens, table, mode):
        return super().forward(tokens)


def build(mode, vocab):
    if mode == "transformer":
        model = AttentionControl(vocab, width=52, context=160)
        nn.init.normal_(model.embedding.weight, std=0.15)
        return model
    return SpanReader(vocab)
