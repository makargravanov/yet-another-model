"""A streaming character model with separate input associations and writable latent slots."""

import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
V15 = ROOT.parent / "v15"
sys.path.insert(0, str(V15))
from adaptive import load as load_base

# isort: split
from memory import State as BaseState  # noqa: F401 - expose the frozen model state

D = 48
H = 20


@dataclass
class Workspace:
    # All of these survive a silent tick. Only hidden, address, query and edges consume text.
    symbols: torch.Tensor
    edges: torch.Tensor
    work: torch.Tensor
    address: torch.Tensor
    query: torch.Tensor
    hidden: torch.Tensor
    reader: torch.Tensor
    cursor: torch.Tensor
    codes: torch.Tensor
    seen: torch.Tensor


class Writer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.GRU(96, H, batch_first=True)
        self.route = nn.Linear(H, 4)
        self.gate = nn.Linear(4, 1)
        self.transform = nn.Linear(D, D, bias=False)
        self.blend = nn.Linear(2 * D, 1)
        self.redirect = nn.Linear(2 * D, 1)
        with torch.no_grad():
            self.route.bias.copy_(torch.tensor([-1.0, -1.0, -1.0, -1.0]))
            self.transform.weight.zero_()
            self.gate.bias.fill_(0.3)
            self.blend.bias.fill_(1.0)
            self.redirect.bias.fill_(-2.0)

    def ingest(self, emb, ids, state=None):
        """Process only the incoming chunk. Slots are allocated for symbols as they appear."""
        b, t = ids.shape
        if not t:
            raise ValueError("empty chunk")
        old = ids.new_empty(0) if state is None else state.symbols
        symbols = torch.unique(torch.cat((old, ids.flatten())), sorted=True)
        n = len(symbols)
        pos = torch.searchsorted(symbols, ids.contiguous())
        one = F.one_hot(pos, n).float()
        seen = one.bool().any(dim=1)
        z = F.normalize(emb[symbols, :D], dim=-1)
        hidden = None if state is None else state.hidden
        h, hidden = self.input(emb[ids], hidden)
        op, wr, qr, _ = self.route(h).sigmoid().chunk(4, -1)
        a = q = one.new_zeros(b, n)
        edges = one.new_zeros(b, n, n)
        work = z.expand(b, -1, -1).clone()
        if state is not None:
            prev = torch.searchsorted(symbols, old)
            a = one.new_zeros(b, n)
            seen[:, prev] |= state.seen
            a[:, prev] = state.address
            q[:, prev] = state.query
            edges[:, prev[:, None], prev[None, :]] = state.edges
            work[:, prev] = state.work
        pending = []
        for token, g, r in zip(one.unbind(1), op.unbind(1), qr.unbind(1)):
            pending.append(a)
            a = a + g * (token - a)
            q = q + r * (token - q)
        # Streaming update E[i] <- (1-w_i) E[i] + w_i token, fused over a chunk.
        w = wr * torch.stack(pending, dim=1)
        keep = torch.cumprod((1 - w).flip(1), dim=1).flip(1)
        weights = w * torch.cat((keep[:, 1:], torch.ones_like(w[:, :1])), dim=1)
        edges = keep[:, 0, :, None] * edges + weights.transpose(1, 2).bmm(one)
        return Workspace(symbols, edges, work, a, q, hidden, one.new_zeros(b, D), q, z, seen)

    def tick(self, state, commit=True):
        """One internal message-passing step, without reading or emitting any text."""
        x = state.work
        msg = state.edges.bmm(x)
        features = torch.stack(
            (state.edges.sum(-1), msg.square().sum(-1), (msg * x).sum(-1), x.square().sum(-1)), dim=-1
        )
        g = self.gate(features).sigmoid()
        proposal = F.normalize((1 - g) * x + g * (msg + self.transform(msg)), dim=-1)
        value = state.cursor[:, None, :].bmm(proposal).squeeze(1)
        r = self.blend(torch.cat((state.reader, value), dim=-1)).sigmoid()
        state.reader = state.reader + r * (value - state.reader)
        # Both versions can move their read cursor, even when the shared slots are read-only.
        dot = F.normalize(state.reader, dim=-1) @ state.codes.T
        weights = (15.0 * dot).masked_fill(~state.seen, -torch.inf).softmax(-1)
        src = state.cursor @ state.codes
        move = self.redirect(torch.cat((src, state.reader), dim=-1)).sigmoid()
        state.cursor = state.cursor + move * (weights - state.cursor)
        if commit:
            state.work = proposal

    def scores(self, emb, state):
        return 15.0 * (F.normalize(state.reader, dim=-1) @ F.normalize(emb[:, :D], dim=-1).T)

    def log_probs(self, emb, state, base):
        gate = self.route(state.hidden[0])[:, 3:4]
        candidate = self.scores(emb, state)
        return torch.logaddexp(
            F.logsigmoid(gate) + F.log_softmax(candidate, dim=-1),
            F.logsigmoid(-gate) + F.log_softmax(base, dim=-1),
        )


class Model(nn.Module):
    def __init__(self, base, commit=True):
        super().__init__()
        self.base = base.eval().requires_grad_(False)
        self.writer = Writer()
        self.commit = commit

    @property
    def emb(self):
        return self.base.emb.weight

    def run(self, state, steps):
        for _ in range(steps):
            self.writer.tick(state, self.commit)


def start(seed, commit=True):
    base, alpha = load_base(V15 / f"adaptive-{seed}.pt")
    return Model(base, commit), alpha


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net, alpha = start(ck["seed"], ck["commit"])
    net.writer.load_state_dict(ck["writer"])
    return net.eval(), alpha


class Stopper(nn.Module):
    """Predict whether to finish from the reader and graph. No task, depth or target input."""

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(5, 12), nn.Tanh(), nn.Linear(12, 1))

    def forward(self, features):
        return self.model(features).squeeze(-1)

    @staticmethod
    def features(state, prior, prev, gate):
        dot = F.normalize(state.reader, dim=-1) @ state.codes.T
        p = (15.0 * dot).masked_fill(~state.seen, -torch.inf).softmax(-1)
        strength = (p * state.edges.sum(-1)).sum(-1)
        change = (state.work - prior).norm(dim=-1).amax(-1)
        similarity = F.cosine_similarity(prev, state.reader)
        return torch.stack((strength, p.amax(-1), change, similarity, gate), -1)


def stop_path(path):
    path = Path(path)
    return path.parent / (path.stem + ".stop.pt")


def load_stopper(path):
    net = Stopper()
    net.load_state_dict(torch.load(stop_path(path), map_location="cpu", weights_only=True))
    return net.eval()
