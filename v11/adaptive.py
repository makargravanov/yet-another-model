"""Graph/GRU from v10 with a learned recurrent reader replacing the old value projection."""

import torch
from torch import nn
from torch.nn import functional as F

from base import MAX_POS, V10, Codec, D, RecurrentModel
from tasks import memory_ids


def pad(seqs):
    return nn.utils.rnn.pad_sequence([torch.tensor(x, dtype=torch.long) for x in seqs], batch_first=True)


def texts(codec, rows):
    return pad([memory_ids(codec, x) for x in rows])


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.address = nn.Linear(D, D, bias=False)
        self.context = nn.Linear(D, 16)
        # Write one mixture from a local window, or send weight to a null value.
        self.write = nn.Sequential(nn.Linear(5 * 16, 48), nn.GELU(), nn.Linear(48, 6))
        self.select = nn.Sequential(nn.Linear(D, 32), nn.Tanh(), nn.Linear(32, 1))
        self.stop = nn.Sequential(nn.Linear(D, 48), nn.GELU(), nn.Linear(48, 1))
        self.inject = nn.Linear(D, D)
        self.sharpness = nn.Parameter(torch.tensor(3.0))

    def keys(self, raw):
        return F.normalize(self.address(raw), dim=-1)

    @staticmethod
    def window(x):
        z = F.pad(x, (0, 0, 2, 2))
        return torch.stack([z[:, j : j + x.size(1)] for j in range(5)], dim=2)

    def store(self, raw):
        k = self.keys(raw)
        local = self.window(self.context(raw)).flatten(2)
        weights = self.write(local).softmax(-1)[..., :5]
        values = (self.window(k) * weights.unsqueeze(-1)).sum(2)
        return k.transpose(1, 2) @ values

    def start(self, question, mask):
        weights = self.select(question).squeeze(-1).masked_fill(mask, -torch.inf).softmax(1)
        return F.normalize((self.keys(question) * weights.unsqueeze(-1)).sum(1), dim=-1)

    def step(self, query, table, codes):
        # Continuous lookup and projection onto the learned vocabulary manifold.
        read = F.normalize((query[:, None, :] @ table).squeeze(1), dim=-1)
        scores = (read @ codes.T) * self.sharpness.clamp(1, 4).exp()
        nxt = F.normalize(scores.softmax(-1) @ codes, dim=-1)
        return nxt, self.stop(nxt * D**0.5).squeeze(-1), scores


class Adaptive(RecurrentModel):
    def __init__(self, vocab):
        super().__init__(vocab)
        del self.value
        self.requires_grad_(False)
        self.reader = Reader()

    def graph(self, ids, slots=None, extra=None):
        if ids.size(1) > MAX_POS or ids.eq(0).all(1).any():
            raise ValueError(f"Expected 1..{MAX_POS} tokens in each event")
        x = self.embedding(ids) + self.pos[: ids.size(1)]
        if extra is not None:
            x = x + self.reader.inject(extra * D**0.5)[:, None, :]
        return self.encoder(x, ids.eq(0), slots)

    def store(self, ids):
        slots = self.graph(ids)[2]
        return slots, self.reader.store(self.embedding(ids))

    def start(self, question):
        return self.reader.start(self.embedding(question), question.eq(0))

    def codes(self):
        return self.reader.keys(self.embedding.weight)

    def observe(self, text, state=None, **options):
        if state is None:
            memory, mask, slots = self.graph(text)
            return memory, mask, (slots, self.reader.store(self.embedding(text)))
        memory, mask, stats = self.answer_state(text, state, **options)
        return memory, mask, stats

    def encode(self, first, late=None, **options):
        if late is None:
            return self.graph(first)[:2]
        return self.answer_state(late, self.store(first), **options)[:2]

    def answer_state(self, question, state, budget=16, erase=False, fixed=False):
        if budget < 1:
            raise ValueError("budget must be positive")
        slots, table = state
        if erase:
            table = torch.zeros_like(table)
        query = self.start(question)
        codes = self.codes()
        count = torch.zeros(len(query), dtype=torch.long)
        halted = torch.zeros(len(query), dtype=torch.bool)
        for _ in range(budget):
            # Compact active rows. Completed queries do not perform further reads.
            active = (~halted).nonzero().flatten()
            if not len(active):
                break
            nxt, logit, _ = self.reader.step(query[active], table[active], codes)
            query = query.index_copy(0, active, nxt)
            count[active] += 1
            if not fixed:
                halted[active] = logit >= 0
        memory, mask, _ = self.graph(question, slots, query)
        return memory, mask, {"reads": count, "halted": halted}


def init(seed):
    checkpoint = torch.load(V10 / f"recurrent-{seed}.pt", weights_only=True, map_location="cpu")
    codec = Codec(checkpoint["pieces"])
    torch.manual_seed(seed)
    model = Adaptive(codec.size)
    mismatch = model.load_state_dict(checkpoint["model"], strict=False)
    assert mismatch.unexpected_keys == ["value.weight"]
    assert all(k.startswith("reader.") for k in mismatch.missing_keys)
    return model, codec


def load(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    codec = Codec(checkpoint["pieces"])
    model = Adaptive(codec.size)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), codec
