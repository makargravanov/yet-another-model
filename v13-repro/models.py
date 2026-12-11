"""Causal character LMs with one shared input/output vocabulary."""
import torch
from torch import nn
from torch.nn import functional as F


class RepeatGRU(nn.Module):
    """Two recurrent layers, with an edge to the previous equal character."""

    def __init__(self, vocab, width=96):
        super().__init__()
        self.vocab, self.width = vocab, width
        self.embedding = nn.Embedding(vocab, width)
        self.encode = nn.GRU(width, width, batch_first=True)
        self.read = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(2 * width, width)
        self.decode = nn.GRU(width, width, batch_first=True)
        self.norm = nn.LayerNorm(width)

    def forward(self, tokens, state=None, *, edges=True, carry=False):
        batch, length = tokens.shape
        embedded = self.embedding(tokens)
        first, h1 = self.encode(embedded, None if state is None else state[0])
        position = torch.arange(length, device=tokens.device).expand_as(tokens)
        order = (tokens * length + position).argsort(dim=1)
        sorted_tokens = tokens.gather(1, order)
        prior = F.pad(order[:, :-1], (1, 0), value=-1)
        prior = prior.masked_fill(sorted_tokens != F.pad(sorted_tokens[:, :-1], (1, 0), value=-1), -1)
        previous = torch.empty_like(prior).scatter_(1, order, prior)
        if not edges:
            message = torch.zeros_like(first)
        else:
            local = first.gather(1, previous.clamp_min(0).unsqueeze(-1).expand_as(first))
            past = (
                torch.zeros_like(first) if state is None
                else state[2].gather(1, tokens.unsqueeze(-1).expand_as(first))
            )
            message = torch.where(previous.unsqueeze(-1) >= 0, local, past)
        fused = first + torch.sigmoid(self.gate(torch.cat((first, message), -1))) * self.read(message)
        decoded, h2 = self.decode(fused, None if state is None else state[1])
        logits = F.linear(self.norm(decoded), self.embedding.weight)
        if not carry:
            return logits
        last = torch.full((batch, self.vocab), -1, device=tokens.device, dtype=torch.long)
        last.scatter_reduce_(1, tokens, position, reduce="amax", include_self=True)
        picked = first.gather(1, last.clamp_min(0).unsqueeze(-1).expand(-1, -1, self.width))
        old = torch.zeros_like(picked) if state is None else state[2]
        return logits, (h1, h2, torch.where(last.unsqueeze(-1) >= 0, picked, old))


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.output = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(batch, length, 3, 4, width // 4).permute(2, 0, 3, 1, 4)
        value = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.output(value.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.norm2(x))


class Transformer(nn.Module):
    def __init__(self, vocab, width=72, context=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width)
        self.positions = nn.Parameter(torch.randn(context, width) * 0.02)
        self.blocks = nn.Sequential(Block(width), Block(width))
        self.norm = nn.LayerNorm(width)

    def forward(self, tokens):
        x = self.embedding(tokens) + self.positions[:tokens.size(1)]
        return F.linear(self.norm(self.blocks(x)), self.embedding.weight)


def build(kind, vocab):
    model = RepeatGRU(vocab) if kind != "transformer" else Transformer(vocab)
    nn.init.normal_(model.embedding.weight, std=0.15)
    return model


def predict(model, kind, tokens):
    return model(tokens) if kind == "transformer" else model(tokens, edges=kind == "graph")
