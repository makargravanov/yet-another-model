"""Finite local neighborhoods plus a monotone, content-addressed prompt tape."""
import torch
from torch import nn
from torch.nn import functional as F

from .models import Generator, clock_ticks, install_rates, mlp


class Stencil(nn.Module):
    """Mix a fixed set of lags in one matrix multiply.

    Source layers may look in both directions. Target layers only use the
    prefix; they need a bounded cache of recent features and no self-attention.
    """

    def __init__(self, width, offsets, dropout):
        super().__init__()
        self.offsets = offsets
        self.left = -min(offsets)
        self.right = max(offsets)
        self.norm = nn.LayerNorm(width)
        self.mix = nn.Sequential(nn.Linear(width * len(offsets), width), nn.GELU(),
                                 nn.Dropout(dropout))

    def forward(self, x, valid=None, previous=None):
        z = self.norm(x)
        if valid is not None:
            z = z.masked_fill(~valid[..., None], 0)
        if previous is not None:
            z = torch.cat((previous, z), dim=1)
        prefix = z.size(1) - x.size(1)
        padded = F.pad(z, (0, 0, self.left - prefix, self.right))
        neighbors = [padded[:, self.left + lag:self.left + lag + x.size(1)] for lag in self.offsets]
        hidden = x + self.mix(torch.cat(neighbors, dim=-1))
        return hidden, z[:, -self.left:]


class StencilMemory(Generator):
    """Read twice; replace all token-level GRUs by parallel local mixing.

    The only unbounded state of the generated sequence is its cumulative
    coordinate, not a recurrent vector. Prompt attention remains dense.
    """

    def __init__(self, vocab, width, inner, dropout=0.0):
        super().__init__(vocab, width, dropout)
        self.source1 = Stencil(width, (-1, 0, 1), dropout)
        self.source2 = Stencil(width, (-4, -2, 0, 2, 4), dropout)
        self.tape_norm = nn.LayerNorm(width)
        self.key_value = nn.Linear(width, 2 * width, bias=False)
        self.global_context = nn.Linear(width, width)
        self.local = nn.ModuleList(Stencil(width, (-8, -4, -2, -1, 0), dropout) for _ in range(2))
        self.queries = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
                                     for _ in range(2))
        self.project_reads = nn.ModuleList(nn.Linear(width, width) for _ in range(2))
        self.mlp = mlp(width, inner, dropout)
        install_rates(self, width, "paced")

    def encode(self, prompts):
        valid = prompts != 0
        h = self.drop(self.embedding(prompts))
        h = self.source1(h, valid)[0]
        h = self.source2(h, valid)[0]
        h = self.tape_norm(h)
        pooled = (h * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        keys, values = self.key_value(h).chunk(2, dim=-1)
        address = clock_ticks(self.source_rate, h, "paced").transpose(1, 2)
        return (keys.transpose(1, 2), values, valid[:, None, :],
                self.global_context(pooled)[:, None], address)

    def decode(self, memory, prefixes, state=None, *, expose_positions=False):
        keys, values, valid, summary, address = memory
        h = self.drop(self.embedding(prefixes)) + summary
        history = []
        for i, (local, query, mix) in enumerate(zip(self.local, self.queries, self.project_reads)):
            h, cache = local(h, previous=state[i] if state is not None else None)
            history.append(cache)
            if i == 0:
                position = clock_ticks(self.target_rate, h, "paced")
                if state is not None:
                    position = position + state[2]
                penalty = 0.25 * (address - position).abs()
            score = (query(h) @ keys) * (keys.size(1) ** -0.5) - penalty
            read = score.masked_fill(~valid, -torch.inf).softmax(-1) @ values
            h = h + self.drop(mix(read))
        logits = self.project(h + self.mlp(h))
        if expose_positions:
            return logits, address.squeeze(1), position.squeeze(-1)
        return logits, (*history, position[:, -1:])
