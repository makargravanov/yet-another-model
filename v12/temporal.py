"""Causal memory over text lines with learned read, write and stopping probabilities."""

import re
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from common import V10, Codec, D, RecurrentModel

HISTORY = 12
WIDTH = 16
FEATURES = 32
LEX = re.compile(r"\w+|[^\w\s]")


def tokens(text):
    seq = LEX.findall(text)
    if not 1 <= len(seq) <= WIDTH:
        raise ValueError(f"Expected 1..{WIDTH} tokens on each line")
    return seq


def category(tok):
    # Spelling matters for equality only. No fixed identifier vocabulary.
    if len(tok) == 1 and tok in "0123456789":
        return int(tok) + 3
    return 1 if tok.isidentifier() else 2


def pointers(history, tok):
    hits = history.get(tok, [])
    return hits + [0] * (HISTORY - len(hits))


def index_lines(sources, live=False):
    """For every token keep the positions of earlier occurrences of its spelling."""
    codes, links, histories = [], [], []
    for text in sources:
        lines = [tokens(line) for line in text.splitlines() if line.strip()]
        if not lines:
            raise ValueError("Empty input")
        history = {}
        rows = []
        for i, line in enumerate(lines):
            rows.append([pointers(history, t) for t in line])
            for j, t in enumerate(line):
                history[t] = [1 + i * WIDTH + j] + history.get(t, [])[: HISTORY - 1]
        if live:  # Negative control: resolve every reference at the end.
            rows = [[pointers(history, t) for t in line] for line in lines]
        codes.append([[category(t) for t in line] for line in lines])
        links.append(rows)
        histories.append(history)
    return pack(codes, links), histories


def pack(codes, links):
    n = max(map(len, codes))
    width = max(len(row) for seq in codes for row in seq)
    zeros = [0] * HISTORY
    empty = [zeros] * width
    x = torch.tensor(
        [
            [line + [0] * (width - len(line)) for line in seq] + [[0] * width] * (n - len(seq))
            for seq in codes
        ]
    )
    prev = torch.tensor(
        [
            [line + [zeros] * (width - len(line)) for line in seq] + [empty] * (n - len(seq))
            for seq in links
        ]
    )
    return x, prev


@dataclass
class Memory:
    history: list
    gates: torch.Tensor
    edges: torch.Tensor
    targets: torch.Tensor
    values: torch.Tensor
    stops: torch.Tensor

    def select(self, index):
        return Memory(
            [self.history[i] for i in index.tolist()],
            *(t[index] for t in (self.gates, self.edges, self.targets, self.values, self.stops)),
        )


class Router(nn.Module):
    def __init__(self, single=False):
        super().__init__()
        self.single = single
        self.token = nn.Embedding(13, 16, padding_idx=0)
        self.position = nn.Parameter(torch.randn(WIDTH, 8) * 0.3)
        self.features = nn.Sequential(nn.Linear(24, FEATURES), nn.GELU())
        self.roles = nn.Linear(FEATURES, 3)  # write gate, value selector, question selector
        self.stop = nn.Linear(FEATURES, 1)
        self.project = nn.Sequential(nn.Linear(FEATURES, D), nn.LayerNorm(D))

    def local(self, ids):
        x = self.token(ids)
        pos = self.position[: ids.size(-1)].expand(*ids.shape, 8)
        f = self.features(torch.cat((x, pos), -1))
        logits = self.roles(f).masked_fill(ids[..., None].eq(0), -1e4)
        return f, logits

    def route(self, prev, gates, weights, additive=False):
        # A soft update with gate g retains (1-g) of the previous content.
        g = gates.gather(1, prev.flatten(1)).reshape_as(prev)
        if not additive:
            retain = F.pad(1 - g[..., :-1], (1, 0), value=1.0).cumprod(-1)
            g = g * retain
        else:
            g = g / g.sum(-1, keepdim=True).clamp_min(1.0)
        mass = (weights.unsqueeze(-1) * g).flatten(2)
        target = ((prev - 1).clamp_min(0) // WIDTH).flatten(2)
        return mass, target

    def store(self, sources, live=False, additive=False):
        (ids, prev), history = index_lines(sources, live)
        f, logits = self.local(ids)
        writes = (
            F.pad(logits[..., 0], (0, 1)).softmax(-1)[..., :-1]
            if self.single
            else logits[..., 0].sigmoid()
        )
        gates = F.pad(writes, (0, WIDTH - ids.size(-1))).flatten(1)
        gates = F.pad(gates, (1, 0))
        weights = logits[..., 1].softmax(-1)
        pooled = (weights[..., None] * f).sum(2)
        edges, targets = self.route(prev, gates, weights, additive)
        return Memory(
            history, gates, edges, targets, self.project(pooled), self.stop(pooled).squeeze(-1).sigmoid()
        )

    @torch.no_grad()
    def append(self, sources, previous=None, live=False, additive=False):
        """Discrete write address for incremental inference. No earlier text is needed."""
        if not self.single:
            raise ValueError("Incremental writes require the single-write checkpoint")
        if previous is not None and (len(sources) != len(previous.history) or live or additive):
            raise ValueError("Use matching batches and causal overwrite for append")
        chunks = [[tokens(line) for line in text.splitlines() if line.strip()] for text in sources]
        if not all(chunks):
            raise ValueError("Empty event")
        b, n = len(chunks), max(map(len, chunks))
        ids = torch.zeros(b, n, WIDTH, dtype=torch.long)
        for i, chunk in enumerate(chunks):
            for j, line in enumerate(chunk):
                ids[i, j, : len(line)] = torch.tensor([category(t) for t in line])
        features, logits = self.local(ids)
        chosen = F.pad(logits[..., 0], (0, 1)).argmax(-1)
        writes = F.one_hot(chosen, WIDTH + 1)[..., :WIDTH].float().flatten(1)
        values = logits[..., 1].softmax(-1)
        pooled = (values.unsqueeze(-1) * features).sum(2)
        old_n = 0 if previous is None else previous.stops.size(1)
        histories = []
        # Keep a version link to each token's address just BEFORE this event.
        # The lookup index only retains the latest write unless testing additive memory.
        depth = HISTORY if additive else 1
        prev = torch.zeros(b, n, WIDTH, depth, dtype=torch.long)
        for i, chunk in enumerate(chunks):
            history = {} if previous is None else previous.history[i].copy()

            def link(j, line, history=history, i=i):
                for k, word in enumerate(line):
                    record = history.get(word)
                    if record:
                        prev[i, j, k, : len(record)] = torch.tensor(record)

            for j, line in enumerate(chunk):
                if not live:
                    link(j, line)
                key = chosen[i, j].item()
                if key < len(line):
                    word = line[key]
                    history[word] = [1 + (old_n + j) * WIDTH + key] + history.get(word, [])[: depth - 1]
            if live:
                for j, line in enumerate(chunk):
                    link(j, line)
            histories.append(history)
        gates = F.pad(writes, (1, 0)) if previous is None else torch.cat((previous.gates, writes), 1)
        edges, targets = self.route(prev, gates, values, additive)
        tensors = (edges, targets, self.project(pooled), self.stop(pooled).squeeze(-1).sigmoid())
        if previous is not None:
            old = (previous.edges, previous.targets, previous.values, previous.stops)
            tensors = tuple(torch.cat((a, b), dim=1) for a, b in zip(old, tensors))
        return Memory(histories, gates, *tensors)

    def start(self, state, questions, additive=False):
        if len(questions) != len(state.history):
            raise ValueError("One question per state required")
        words = [tokens(q) for q in questions]
        ids, prev = pack(
            [[[category(t) for t in line]] for line in words],
            [[[pointers(h, t) for t in row]] for h, row in zip(state.history, words)],
        )
        _, logits = self.local(ids)
        weights = logits[..., 2].softmax(-1)
        mass, target = self.route(prev, state.gates, weights, additive)
        return torch.zeros_like(state.stops).scatter_add(1, target.squeeze(1), mass.squeeze(1))

    @staticmethod
    def advance(mass, edges, targets):
        return torch.zeros_like(mass).scatter_add(
            1, targets.flatten(1), (mass[..., None] * edges).flatten(1)
        )


class Temporal(RecurrentModel):
    def __init__(self, vocab, single=False):
        super().__init__(vocab)
        del self.value
        self.requires_grad_(False)
        self.router = Router(single)

    def encode(self, first, late=None):
        if late is not None:
            raise ValueError("Use store and ask for late questions")
        return self.observe(first)[:2]

    def observe(self, text, state=None):
        if state is not None:
            raise ValueError("Use store and ask for late questions")
        x = self.embedding(text) + self.pos[: text.size(1)]
        return self.encoder(x, text.eq(0))

    def store(self, sources, soft=False, **opts):
        if self.router.single and not self.training and not soft:
            return self.router.append(sources, **opts)
        return self.router.store(sources, **opts)

    def append(self, state, sources):
        return self.router.append(sources, state)

    @torch.inference_mode()
    def ask(self, state, questions, budget=24, additive=False):
        if budget < 1:
            raise ValueError("budget must be positive")
        mass = self.router.start(state, questions, additive)
        batch = len(mass)
        active = torch.arange(batch)
        reads = torch.zeros(batch, dtype=torch.long)
        halted = torch.zeros(batch, dtype=torch.bool)
        chosen = torch.zeros_like(mass)
        for i in range(budget):
            current = mass[active]
            current = current / current.sum(1, keepdim=True).clamp_min(1e-12)
            done = current * state.stops[active]
            stop = done.sum(1) >= 0.5
            reads[active] += 1
            halted[active] = stop
            chosen[active] = torch.where(
                stop[:, None], done / done.sum(1, keepdim=True).clamp_min(1e-12), current
            )
            active = active[~stop]
            if not len(active) or i + 1 == budget:
                break
            mass[active] = self.router.advance(
                (current - done)[~stop], state.edges[active], state.targets[active]
            )
        values = chosen[:, None, :] @ state.values
        output = self.generate(values, torch.zeros((batch, 1), dtype=torch.bool))
        return output, reads, halted


def init(seed, single=False):
    checkpoint = torch.load(V10 / f"recurrent-{seed}.pt", weights_only=True, map_location="cpu")
    codec = Codec(checkpoint["pieces"])
    torch.manual_seed(seed)
    model = Temporal(codec.size, single)
    mismatch = model.load_state_dict(checkpoint["model"], strict=False)
    assert mismatch.unexpected_keys == ["value.weight"]
    assert all(k.startswith("router.") for k in mismatch.missing_keys)
    return model, codec


def load(path):
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    codec = Codec(checkpoint["pieces"])
    model = Temporal(codec.size, checkpoint.get("config", {}).get("single", False))
    model.load_state_dict(checkpoint["model"])
    return model.eval(), codec
