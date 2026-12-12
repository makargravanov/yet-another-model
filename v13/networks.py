"""One causal text path per model, with the same vocabulary and output objective."""

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

EMB = 96
HID = 128
MEM = 48
DEGREE = 4
CONTEXT = 128


def previous(ids):
    """Previous K equal symbols, most recent first. Stable ordering prevents future edges."""
    b, n = ids.shape
    order = ids.argsort(dim=1, stable=True)
    offsets = torch.arange(1, DEGREE + 1)
    rank = order.argsort(1)
    pos = (rank.unsqueeze(-1) - offsets).clamp_min(0)
    idx = order.gather(1, pos.flatten(1)).reshape(b, n, DEGREE)
    same = ids.gather(1, idx.flatten(1)).view_as(idx) == ids.unsqueeze(-1)
    return torch.where(same & (rank.unsqueeze(-1) >= offsets), idx, -1)


@dataclass
class Stream:
    first: torch.Tensor | None = None
    second: torch.Tensor | None = None
    records: dict = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=DEGREE)))
    pending: deque = field(default_factory=lambda: deque(maxlen=4))


class GraphLM(nn.Module):
    """GRU chain with versioned links to earlier occurrences of the same symbol."""

    def __init__(self, vocab):
        super().__init__()
        self.emb = nn.Embedding(vocab, EMB)
        self.first = nn.GRU(EMB, HID, batch_first=True)
        self.kv = nn.Linear(HID, 3 * MEM)
        self.query = nn.Linear(HID, MEM)
        self.update = nn.Linear(2 * MEM, MEM)
        self.norm = nn.LayerNorm(MEM)
        self.recency = nn.Parameter(torch.zeros(DEGREE))
        self.second = nn.GRU(HID + MEM, HID, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(HID), nn.Linear(HID, vocab))

    def read(self, h, keys, values, valid, rounds=2):
        q = self.query(h)
        for _ in range(rounds):
            scores = (keys * q.unsqueeze(-2)).sum(-1) / math.sqrt(MEM) + self.recency
            scores = scores.masked_fill(~valid, -torch.inf)
            # Additional zero-value edge makes ignoring history possible.
            weights = F.pad(scores, (0, 1)).softmax(-1)[..., :-1]
            message = (values * weights.unsqueeze(-1)).sum(-2)
            q = self.norm(q + self.update(torch.cat((q, message), -1)).tanh())
        return q

    def forward(self, ids, links=True, rounds=2):
        h, _ = self.first(self.emb(ids))
        k, one, four = self.kv(h).chunk(3, -1)
        idx = previous(ids)
        rows = torch.arange(ids.size(0))[:, None, None]
        keys = k[rows, idx.clamp_min(0)]
        # Payload from j+1 and j+4 is available only AFTER those positions were consumed.
        older = idx + 4 <= torch.arange(ids.size(1))[None, :, None]
        value = one[rows, idx + 1] + four[rows, (idx + 4).clamp_max(ids.size(1) - 1)] * older.unsqueeze(
            -1
        )
        q = self.read(h, keys, value, (idx >= 0) & links, rounds)
        z, _ = self.second(torch.cat((h, q), -1))
        return self.head(z)

    @torch.inference_mode()
    def step(self, token, state, links=True, rounds=2):
        # One example. Reuse hidden vectors; no prefix text needed.
        x = self.emb.weight[token].reshape(1, 1, -1)
        h, state.first = self.first(x, state.first)
        k, one, four = self.kv(h).reshape(3, MEM).unbind(0)
        if state.pending:
            state.pending[-1][1] = one.clone()
        if len(state.pending) == 4:
            state.pending[0][1] = state.pending[0][1] + four
        history = state.records[token]
        keys = h.new_zeros(1, 1, DEGREE, MEM)
        values = torch.zeros_like(keys)
        valid = torch.zeros(1, 1, DEGREE, dtype=torch.bool, device=h.device)
        for i, (key, value) in enumerate(history):
            keys[0, 0, i] = key
            values[0, 0, i] = value
            valid[0, 0, i] = links
        q = self.read(h, keys, values, valid, rounds)
        item = [k.clone(), torch.zeros_like(one)]
        history.appendleft(item)
        state.pending.append(item)
        z, state.second = self.second(torch.cat((h, q), -1), state.second)
        return self.head(z)[0, 0]


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(EMB)
        self.qkv = nn.Linear(EMB, 3 * EMB)
        self.out = nn.Linear(EMB, EMB)
        self.ff = nn.Sequential(
            nn.LayerNorm(EMB), nn.Linear(EMB, width), nn.GELU(), nn.Linear(width, EMB)
        )

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, 4, d // 4).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)


class TransformerLM(nn.Module):
    def __init__(self, vocab, width=198):
        super().__init__()
        self.emb = nn.Embedding(vocab, EMB)
        self.pos = nn.Parameter(torch.randn(CONTEXT, EMB) * 0.25)
        self.blocks = nn.Sequential(*(Block(width) for _ in range(3)))
        self.head = nn.Sequential(nn.LayerNorm(EMB), nn.Linear(EMB, vocab))

    def forward(self, ids):
        return self.head(self.blocks(self.emb(ids) + self.pos[: ids.size(1)]))


class PlainGRU(nn.Module):
    """Two recurrent layers with no explicit retrieval edges."""

    def __init__(self, vocab):
        super().__init__()
        self.emb = nn.Embedding(vocab, EMB)
        self.rnn = nn.GRU(EMB, 144, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(144), nn.Linear(144, vocab))

    def forward(self, ids):
        return self.head(self.rnn(self.emb(ids))[0])

    @torch.inference_mode()
    def step(self, token, state, links=False):
        h, state.first = self.rnn(self.emb.weight[token].reshape(1, 1, -1), state.first)
        return self.head(h)[0, 0]


def build(kind, vocab):
    return {"graph": GraphLM, "transformer": TransformerLM, "gru": PlainGRU}[kind](vocab)
