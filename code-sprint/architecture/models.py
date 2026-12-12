"""A recurrent cursor memory and a pre-LN encoder/decoder Transformer.

Both condition on the complete English prompt and generate every code token.
Neither sees future solution tokens, unit tests or task-family annotations.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class Generator(nn.Module):
    def __init__(self, vocab, width, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab, width)
        nn.init.normal_(self.embedding.weight, std=0.12)
        self.drop = nn.Dropout(dropout)
        self.final_norm = nn.LayerNorm(width)

    def project(self, hidden):
        return F.linear(self.final_norm(hidden), self.embedding.weight)

    def forward(self, prompts, prefixes, *, addresses=False):
        memory = self.encode(prompts)
        if addresses:
            return self.decode(memory, prefixes, expose_positions=True)
        return self.decode(memory, prefixes)[0]


def mlp(width, inner, dropout):
    return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, inner), nn.GELU(),
                         nn.Linear(inner, width), nn.Dropout(dropout))


def clock_ticks(rate, hidden, mode):
    """Prefix positions, measured independently in source and generated text."""
    if mode == "diagonal":
        return hidden.new_ones((*hidden.shape[:2], 1)).cumsum(1)
    logits = rate(hidden)
    if mode == "paced":
        return (1.0 + 0.6 * (0.5 * logits).tanh()).cumsum(1)
    return (0.03 + 1.94 * logits.sigmoid()).cumsum(1)


def install_rates(module, width, mode):
    module.source_rate = None
    module.target_rate = None
    if mode in ("clock", "paced"):
        module.source_rate = nn.Linear(width, 1)
        module.target_rate = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        if mode == "paced":
            # Start on the diagonal instead of committing to a random speed.
            for projection in (module.source_rate, module.target_rate[-1]):
                nn.init.zeros_(projection.weight)
                nn.init.zeros_(projection.bias)


class CursorMemory(Generator):
    """Two reads from a prompt tape per emitted token.

    The first read asks where the decoder is. The second can refine content
    matches via a learned shift of the previous token's first address. Shifts
    are local on the tape; content addressing itself is dense. At training
    time all shifts and both reads can run in parallel across target tokens.
    """

    def __init__(self, vocab, width=96, dropout=0.0, cursor=True, clock=None):
        super().__init__(vocab, width, dropout)
        if width % 2:
            raise ValueError("Recurrent width must be even")
        self.cursor = cursor
        self.clock = clock
        self.left = nn.GRU(width, width // 2, batch_first=True)
        self.right = nn.GRU(width, width // 2, batch_first=True)
        self.tape_norm = nn.LayerNorm(width)
        self.key_value = nn.Linear(width, 2 * width, bias=False)

        self.controller = nn.GRU(width, width, batch_first=True)
        self.first_query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.mix = nn.Linear(width * 2, width)
        self.update = nn.GRU(width, width, batch_first=True)
        self.second_query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        if cursor:
            self.move = nn.Linear(width, 6)
        self.merge = nn.Linear(width * 2, width)
        self.mlp = mlp(width, 2 * width, dropout)
        if clock:
            # Both streams learn monotonically increasing coordinates, without
            # any alignment labels. Small learned increments can effectively
            # skip punctuation or linger across a long generated expression.
            install_rates(self, width, clock)
        self.dual = bool(clock and cursor)
        if self.dual:
            self.policy = nn.Linear(width, 2)

    def encode(self, prompts):
        valid = prompts != 0
        lengths = valid.sum(1, keepdim=True)
        x = self.drop(self.embedding(prompts))
        # Reverse each unpadded prefix separately. A padded suffix must not
        # affect the backward state or another example's free prediction.
        rev = (lengths - 1 - torch.arange(x.size(1), device=x.device)).clamp_min(0)
        reverse = rev[..., None].expand_as(x)
        left = self.left(x)[0]
        right = self.right(x.gather(1, reverse))[0]
        last = (lengths - 1)[..., None].expand(-1, -1, left.size(-1))
        summary = torch.cat([h.gather(1, last) for h in (left, right)], -1)
        tape = torch.cat([left, right.gather(1, rev[..., None].expand_as(right))], -1)
        tape = self.tape_norm(tape)
        keys, values = self.key_value(tape).chunk(2, dim=-1)
        memory = (keys.transpose(1, 2), values, valid[:, None, :], summary.transpose(0, 1).contiguous())
        if self.clock:
            positions = clock_ticks(self.source_rate, tape, self.clock).transpose(1, 2)
            if self.dual:
                pooled = (tape * valid[..., None]).sum(1, keepdim=True) / lengths[..., None]
                return (*memory, positions, pooled)
            return (*memory, positions)
        return memory

    def move_prior(self, context, first, previous):
        history = torch.cat([previous, first[:, :-1]], 1)
        padded = F.pad(history, (2, 2))
        # Learned local transition distribution: back two, back one, stay,
        # forward one, forward two (orientation reflected by unfold).
        shifts, trust = self.move(context).split((5, 1), -1)
        shifted = (padded.unfold(2, 5, 1) * shifts.softmax(-1).unsqueeze(2)).sum(-1)
        return trust.sigmoid() * shifted.clamp_min(1e-5).log()

    def decode(self, memory, prefixes, state=None, *, expose_positions=False):
        keys, values, valid, summary = memory[:4]
        if state is None:
            size = keys.size(2) if self.cursor else 1
            state = summary, summary, values.new_zeros((keys.size(0), 1, size))
            if self.dual:
                state = (*state, values.new_zeros((keys.size(0), 1, 1)))
        trace, h1 = self.controller(self.drop(self.embedding(prefixes)), state[0])
        scale = keys.size(1) ** -0.5
        scores = (self.first_query(trace) @ keys) * scale
        gate1, gate2 = 1.0, 1.0
        if self.dual:
            # Prompt summary and decoder history, never a task/family label.
            normalized = F.layer_norm(trace, (trace.size(-1),))
            gate1, gate2 = self.policy(normalized + memory[5]).sigmoid().chunk(2, dim=-1)
        if self.clock:
            # No normalization by target length: the end of the continuation
            # cannot be known at inference. Only prior accumulated ticks carry.
            target = clock_ticks(self.target_rate, trace, self.clock) + state[-1]
            penalty = (memory[4] - target).abs() * 0.25
            scores = scores - gate1 * penalty
        first = scores.masked_fill(~valid, -torch.inf).softmax(-1)
        combined = self.mix(torch.cat([trace, first @ values], -1))
        context, h2 = self.update(self.drop(combined), state[1])
        logits = (self.second_query(context) @ keys) * scale
        if self.cursor:
            prior = self.move_prior(context, first, state[2])
            logits = logits + ((1 - gate2) * prior if self.dual else prior)
        if self.clock:
            logits = logits - gate2 * penalty
        second = logits.masked_fill(~valid, -torch.inf).softmax(-1)
        hidden = context + self.merge(torch.cat([trace, second @ values], -1))
        carry = target[:, -1:] if self.clock else first[:, -1:]
        next_state = (h1, h2, first[:, -1:], carry) if self.dual else (h1, h2, carry)
        logits = self.project(hidden + self.mlp(hidden))
        if expose_positions:
            if not self.clock:
                raise ValueError("This model has no address clock")
            return logits, memory[4].squeeze(1), target.squeeze(-1)
        return logits, next_state


class Attention(nn.Module):
    """Multi-head dot product attention, including an incremental KV cache."""

    def __init__(self, width, heads=4, rotary=False):
        super().__init__()
        if width % heads:
            raise ValueError("Transformer width must be divisible by head count")
        self.heads = heads
        self.rotary = rotary
        if rotary:
            d = width // heads
            if d % 2:
                raise ValueError("Rotary head width must be even")
            pos = torch.arange(2048, dtype=torch.float32)[:, None]
            phase = pos * torch.exp(-math.log(10000) * torch.arange(0, d, 2) / d)
            self.register_buffer("cos", phase.cos(), persistent=False)
            self.register_buffer("sin", phase.sin(), persistent=False)
        self.query = nn.Linear(width, width)
        self.key_value = nn.Linear(width, 2 * width)
        self.output = nn.Linear(width, width)

    def _heads(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def rotate(self, x, offset):
        if not self.rotary:
            return x
        end = offset + x.size(-2)
        c, s = self.cos[offset:end], self.sin[offset:end]
        a, b = x.chunk(2, dim=-1)
        return torch.cat([a * c - b * s, a * s + b * c], dim=-1)

    def kv(self, x, offset=0):
        k, v = self.key_value(x).chunk(2, dim=-1)
        return self.rotate(self._heads(k), offset), self._heads(v)

    def forward(self, x, kv, mask=None, causal=False, offset=0):
        q = self.rotate(self._heads(self.query(x)), offset)
        h = F.scaled_dot_product_attention(q, *kv, attn_mask=mask, is_causal=causal)
        return self.output(h.transpose(1, 2).reshape_as(x))


class TransformerBlock(nn.Module):
    def __init__(self, width, inner, dropout, decoder, rotary, *, heads=4):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attn = Attention(width, heads=heads, rotary=rotary)
        self.drop = nn.Dropout(dropout)
        self.mlp = mlp(width, inner, dropout)
        if decoder:
            self.cross_norm = nn.LayerNorm(width)
            self.cross = Attention(width, heads=heads, rotary=rotary)

    def forward(self, x, mask, tape=None, previous=None):
        z = self.norm(x)
        offset = previous[0].size(2) if previous is not None else 0
        kv = self.attn.kv(z, offset)
        if previous is not None:
            if x.size(1) != 1:
                raise ValueError("Incremental decoding appends one token")
            kv = tuple(torch.cat([old, new], dim=2) for old, new in zip(previous, kv))
        if tape is None:
            x = x + self.drop(self.attn(z, kv, mask=mask))
        else:
            x = x + self.drop(self.attn(z, kv, causal=previous is None, offset=offset))
            x = x + self.drop(self.cross(self.cross_norm(x), tape, mask=mask, offset=offset))
        return x + self.mlp(x), kv


class Transformer(Generator):
    """Two encoder and two decoder blocks by default, sinusoidal positions."""

    def __init__(self, vocab, width, inner, dropout=0.0, layers=2, rotary=False, clock=None):
        super().__init__(vocab, width, dropout)
        self.rotary = rotary
        self.encoder = nn.ModuleList(TransformerBlock(width, inner, dropout, False, rotary)
                                     for _ in range(layers))
        self.decoder = nn.ModuleList(TransformerBlock(width, inner, dropout, True, rotary)
                                     for _ in range(layers))
        self.tape_norm = nn.LayerNorm(width)
        pos = torch.arange(2048, dtype=torch.float32)[:, None]
        angle = pos * torch.exp(-math.log(10000) * torch.arange(0, width, 2) / width)
        table = torch.stack([angle.sin(), angle.cos()], dim=2).flatten(1)
        self.register_buffer("positions", table, persistent=False)
        self.clock = clock
        if clock:
            install_rates(self, width, clock)

    def embed(self, tokens, start=0):
        if self.rotary:
            return self.drop(self.embedding(tokens))
        pos = self.positions[start:start + tokens.size(1)]
        return self.drop(self.embedding(tokens) + 0.12 * pos)

    def encode(self, prompts):
        x = self.embed(prompts)
        mask = (prompts != 0)[:, None, None, :]
        for block in self.encoder:
            x = block(x, mask)[0]
        x = self.tape_norm(x)
        memory = [block.cross.kv(x) for block in self.decoder], mask
        if self.clock:
            positions = clock_ticks(self.source_rate, x, self.clock).transpose(1, 2)
            return (*memory, positions)
        return memory

    def decode(self, memory, prefixes, state=None, *, expose_positions=False):
        tapes, mask = memory[:2]
        start = state[0][0].size(2) if state else 0
        x = self.embed(prefixes, start)
        if self.clock:
            # Hybrid control: retain rotary attention, add a shared cross-
            # attention bias. Target ticks use only the last token embedding.
            target = clock_ticks(self.target_rate, x, self.clock)
            if state is not None:
                target = target + state[-1]
            bias = -0.25 * (memory[2] - target).abs()
            mask = bias.unsqueeze(1).masked_fill(~mask, -torch.inf)
        cache = []
        for i, block in enumerate(self.decoder):
            x, kv = block(x, mask, tapes[i], state[i] if state else None)
            cache.append(kv)
        if self.clock:
            cache.append(target[:, -1:])
        if expose_positions:
            if not self.clock:
                raise ValueError("This model has no address clock")
            return self.project(x), memory[2].squeeze(1), target.squeeze(-1)
        return self.project(x), cache


def build(kind, vocab, width=96, dropout=0.0):
    """Choose Transformer FFN size to match the *actual* recurrent parameter budget."""
    if kind in ("dual", "dual-recursive"):
        model = CursorMemory(vocab, width, dropout, cursor=True, clock="paced")
        if kind == "dual-recursive":
            from .recursive_controller import replace_controller
            return replace_controller(model, width, dropout)
        return model
    if kind in ("memory", "nocursor", "clock", "diagonal", "paced"):
        clock = kind if kind in ("clock", "diagonal", "paced") else None
        return CursorMemory(vocab, width, dropout, cursor=kind == "memory", clock=clock)
    if kind == "stencil":
        from .stencil import StencilMemory
        with torch.random.fork_rng(devices=[]):
            budget = parameter_count(CursorMemory(vocab, width))
            base = parameter_count(StencilMemory(vocab, width, 1))
        inner = 1 + round((budget - base) / (2 * width + 1))
        return StencilMemory(vocab, width, inner, dropout)
    if kind not in ("transformer", "rotary", "rclock"):
        raise ValueError(f"Unknown kind: {kind}")
    tw = 8 * round(width * (2 / 3) / 8)
    with torch.random.fork_rng(devices=[]):
        budget = parameter_count(CursorMemory(vocab, width))
        base = parameter_count(Transformer(vocab, tw, 1))
    # Each of four feed-forward expansions adds 2 * tw weights + 1 bias.
    inner = 1 + round((budget - base) / (4 * (2 * tw + 1)))
    if inner < tw:
        raise ValueError("Model too small for matching a dense Transformer")
    return Transformer(vocab, tw, inner, dropout, rotary=kind != "transformer",
                       clock="paced" if kind == "rclock" else None)
