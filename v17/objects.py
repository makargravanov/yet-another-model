"""Neural segmenter and persistent memory of binding events for a character LM."""

import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "v16"))
from workspace import V15, load_base

H = 20
D = 96
N_GATES = 4


@dataclass
class State:
    hidden: torch.Tensor
    span: torch.Tensor
    key: torch.Tensor
    query: torch.Tensor
    keys: torch.Tensor
    values: torch.Tensor
    strength: torch.Tensor
    edges: torch.Tensor
    work: torch.Tensor
    pending: torch.Tensor


def last_match(p):
    """p[...,j] is acceptance of event j. Later accepted events shadow earlier ones."""
    suffix = (1 - p).flip(-1).cumprod(-1).flip(-1)
    return p * torch.cat([suffix[..., 1:], torch.ones_like(p[..., :1])], -1)


def latch(x, g, init):
    """Inclusive leaky latch scan. Works at chunk boundaries."""
    values = []
    for token, gate in zip(x.unbind(1), g.unbind(1)):
        init = init + gate * (token - init)
        values.append(init)
    return torch.stack(values, 1)


class Objects(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.gru = nn.GRU(D, H, batch_first=True)
        self.flags = nn.Linear(H, N_GATES)
        self.route = nn.Linear(H, 3)
        self.tail = nn.Parameter(torch.zeros(vocab))
        self.bias = nn.Parameter(torch.tensor(2.0))
        self.scale = nn.Parameter(torch.tensor(1.35))
        self.metric = nn.Parameter(torch.zeros(D))
        with torch.no_grad():
            self.flags.bias.copy_(torch.tensor([1.0, -1.0, -1.0, -1.0]))

    def match(self, ref, keys, strength):
        # A learned diagonal distance in the space of ordered span codes.
        metric = (self.metric * 0.5).exp()
        a, b = ref * metric, keys * metric
        dist = a.square().sum(-1, True) + b.square().sum(-1)[:, None, :] - 2 * a.bmm(b.transpose(1, 2))
        return (self.bias - self.scale.exp() * dist.clamp_min(0)).sigmoid() * strength[:, None, :]

    def encode(self, emb, ids, state=None):
        h, hidden = self.gru(emb[ids], None if state is None else state.hidden)
        flags = self.flags(h)
        return hidden, flags, self.route(h)

    def spans(self, x, take, span):
        # One circular shift per character makes the sum order-sensitive.
        before = []
        for code, gate in zip(x.unbind(1), take.unbind(1)):
            before.append(span)
            span = gate * (span.roll(1, -1) + code)
        return torch.stack(before, 1), span

    def ingest(self, emb, ids, state=None, compact=True, lengths=None):
        """Training keeps soft candidates at all positions. At test time allocate on a gate crossing."""
        hidden, flags, route = self.encode(emb, ids, state)
        gates = flags.sigmoid()
        if lengths is not None:
            gates = gates * (torch.arange(ids.size(1))[None, :] < lengths[:, None]).unsqueeze(-1)
        take, key, store, ask = gates.chunk(4, -1)
        init = emb.new_zeros(len(ids), D)
        spans, span = self.spans(
            F.normalize(emb[ids], dim=-1), take, init if state is None else state.span
        )
        keys = latch(spans, key, init if state is None else state.key)
        last_key = keys[:, -1].clone()
        query = latch(spans, ask, init if state is None else state.query)[:, -1].clone()
        strength = store.squeeze(-1)
        if compact:
            keep = strength >= 0.5
            # Pack each stream separately, padding to the maximum number of events.
            count = keep.sum(1)
            width = int(count.max())
            idx = keep.int().argsort(dim=1, descending=True, stable=True)[:, :width]
            batch = torch.arange(len(ids))[:, None]
            strength = strength[batch, idx] * (torch.arange(width) < count[:, None])
            keys = keys[batch, idx]
            spans = spans[batch, idx]
        width = keys.size(1)
        if width == 0 and state is not None:
            return (
                State(
                    hidden,
                    span,
                    last_key,
                    query,
                    state.keys,
                    state.values,
                    state.strength,
                    state.edges,
                    state.work,
                    state.pending,
                ),
                route,
                flags,
            )
        work = torch.zeros_like(spans)
        pending = strength.new_ones((*strength.shape, 1))
        values = spans
        if state is not None:
            keys = torch.cat([state.keys, keys], 1)
            values = torch.cat([state.values, values], 1)
            strength = torch.cat([state.strength, strength], 1)
            work = torch.cat([state.work, work], 1)
            pending = torch.cat([state.pending, pending], 1)
        match = self.match(spans, keys, strength).tril(keys.size(1) - width - 1)
        edges = last_match(match)
        if state is not None:
            edges = torch.cat([F.pad(state.edges, (0, width)), edges], 1)
        return (
            State(hidden, span, last_key, query, keys, values, strength, edges, work, pending),
            route,
            flags,
        )

    def address(self, state):
        return last_match(self.match(state.query[:, None, :], state.keys, state.strength))

    def tick(self, state):
        # A new cell starts empty. A value spreads by one edge on each silent step.
        e = state.edges
        state.pending = e.detach().bmm(state.pending)
        state.work = (1 - e.sum(-1, True)) * state.values + e.bmm(state.work)

    def read(self, state):
        return self.address(state).bmm(state.work).squeeze(1)

    def scores(self, emb, value):
        return 18.0 * (F.normalize(value, dim=-1) @ F.normalize(emb, dim=-1).T)

    def output(self, emb, value, route, base):
        heads = torch.stack([base, self.scores(emb, value), self.tail.expand_as(base)], 1)
        return (heads.log_softmax(-1) + route.log_softmax(-1)[:, :, None]).logsumexp(1)


class Model(nn.Module):
    def __init__(self, seed):
        super().__init__()
        base, self.alpha = load_base(V15 / f"adaptive-{seed}.pt")
        self.base = base.eval().requires_grad_(False)
        self.objects = Objects(self.alpha.size)

    @property
    def emb(self):
        return self.base.emb.weight


def load(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net = Model(checkpoint["seed"])
    net.objects.load_state_dict(checkpoint["objects"])
    return net.eval()


class Stopper(nn.Module):
    """Two parameters calibrate the remaining weight carried by unresolved links."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(-2.0))
        self.rate = nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def features(address, pending):
        return address.bmm(pending).flatten().clamp_min(1e-7).log()

    def forward(self, x):
        return self.bias - F.softplus(self.rate) * x


def load_stop(path):
    model = Stopper()
    model.load_state_dict(
        torch.load(Path(path).with_suffix(".stop.pt"), map_location="cpu", weights_only=True)
    )
    return model.eval()
