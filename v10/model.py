"""Recurrent bipartite graph encoder and a dense Transformer control."""

import math

import torch
from torch import nn
from torch.nn import functional as F

D = 96
HEADS = 4
SLOTS = 8
BLOCK = 4
STEPS = 3
MAX_POS = 256


class Graph(nn.Module):
    """Fixed local links + recurrent, content-dependent token/region ↔ slot edges."""

    def __init__(self):
        super().__init__()
        self.initial = nn.Parameter(torch.randn(SLOTS, D))
        self.region = nn.Parameter(torch.randn(D))
        self.local = nn.Linear(3 * D, D)
        self.pre = nn.LayerNorm(D)
        self.key_value = nn.Linear(D, 2 * D)
        self.keep = nn.Parameter(torch.zeros(HEADS, 1, 1))
        self.message = nn.Linear(D, D)
        self.tree = nn.Linear(D, D)
        self.gate = nn.Linear(D, D)
        self.ff = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 256), nn.GELU(), nn.Linear(256, D))
        self.norm = nn.LayerNorm(D)

    def forward(self, x, mask, state=None, steps=STEPS, routing="learned"):
        b, n, d = x.shape
        pad = (-n) % BLOCK
        mask = F.pad(mask, (0, pad), value=True)
        x = F.pad(x, (0, 0, 0, pad))
        length = n + pad
        nb = length // BLOCK
        valid = (~mask).unsqueeze(-1)
        counts = valid.view(b, nb, BLOCK, 1).sum(2)
        masked = torch.cat((mask, counts.squeeze(-1) == 0), 1)
        slots = self.initial.expand(b, -1, -1) if state is None else state

        def pool(t):
            return (t * valid).view(b, nb, BLOCK, d).sum(2) / counts.clamp_min(1)

        # Spatial neighborhood of size 3. Padded positions never send messages.
        z = F.pad(x * valid, (0, 0, 1, 1))
        x = x + self.local(torch.cat((z[:, :-2], x, z[:, 2:]), -1))
        nodes = torch.cat((x, pool(x) + self.region, slots), 1)
        edges = None
        for _ in range(steps):
            z = self.pre(nodes)
            keys, vals = self.key_value(z).view(b, -1, 2, HEADS, d // HEADS).permute(2, 0, 3, 1, 4)
            # [batch, head, slots, tokens + regions]. Never build N × N scores.
            scores = keys[:, :, -SLOTS:] @ keys[:, :, :-SLOTS].transpose(-1, -2) / math.sqrt(d // HEADS)
            if routing == "uniform":
                scores = torch.zeros_like(scores)
            if edges is not None and routing != "forget":
                scores = scores + self.keep.sigmoid() * edges
            edges = scores
            read = scores.masked_fill(masked[:, None, None, :], -torch.inf).softmax(-1)
            write = scores.transpose(-1, -2).softmax(-1)
            inbox = torch.cat((write @ vals[:, :, -SLOTS:], read @ vals[:, :, :-SLOTS]), 2)
            inbox = inbox.transpose(1, 2).reshape(b, -1, d)
            parents = z[:, length : length + nb].repeat_interleave(BLOCK, dim=1)
            tree = torch.cat((parents, pool(z[:, :length]), z[:, -SLOTS:]), 1)
            update = self.message(inbox) + self.tree(tree)
            nodes = nodes + self.gate(z).sigmoid() * update
            nodes = nodes + self.ff(nodes)
        nodes = self.norm(nodes)
        return nodes, F.pad(masked, (0, SLOTS)), nodes[:, -SLOTS:].clone()


def dense_encoder(width):
    layer = nn.TransformerEncoderLayer(
        D, HEADS, width, dropout=0, activation="gelu", batch_first=True, norm_first=True
    )
    return nn.TransformerEncoder(layer, 2, nn.LayerNorm(D), enable_nested_tensor=False)


class TextModel(nn.Module):
    def __init__(self, kind, vocab):
        super().__init__()
        self.kind = kind
        self.embedding = nn.Embedding(vocab, D, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(MAX_POS, D) * 0.55)
        self.out_pos = nn.Parameter(torch.randn(MAX_POS, D) * 0.55)
        layer = nn.TransformerDecoderLayer(
            D, HEADS, 2 * D, dropout=0, activation="gelu", batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(layer, 2, nn.LayerNorm(D))
        self.output = nn.Linear(D, vocab)
        self.register_buffer(
            "future", torch.ones(MAX_POS, MAX_POS, dtype=torch.bool).triu(1), persistent=False
        )
        self.encoder = Graph() if kind == "graph" else dense_encoder(128)
        # Reinitialize cloned layers independently.
        for module in self.modules():
            if isinstance(module, (nn.TransformerEncoderLayer, nn.TransformerDecoderLayer)):
                for p in module.parameters():
                    if p.dim() > 1:
                        nn.init.xavier_uniform_(p)

    def observe(self, text, state=None, **options):
        if text.size(1) > MAX_POS:
            raise ValueError(f"Limit is {MAX_POS} pieces per input")
        x = self.embedding(text) + self.pos[: text.size(1)]
        mask = text.eq(0)
        if self.kind == "graph":
            return self.encoder(x, mask, state, **options)
        if state is not None or options:
            raise ValueError("Dense control receives the complete input")
        return self.encoder(x, src_key_padding_mask=mask), mask, None

    def encode(self, first, late=None, reset=False, **options):
        if late is None:
            return self.observe(first, **options)[:2]
        if self.kind == "dense":
            joined = torch.cat((first, late), 1)
            order = joined.eq(0).long().argsort(dim=1, stable=True)
            return self.observe(joined.gather(1, order))[:2]
        slots = None if reset else self.observe(first, **options)[2]
        return self.observe(late, slots, **options)[:2]

    def decode(self, memory, mask, prefix):
        n = prefix.size(1)
        x = self.embedding(prefix) + self.out_pos[:n]
        out = self.decoder(
            x, memory, tgt_mask=self.future[:n, :n], memory_key_padding_mask=mask, tgt_is_causal=True
        )
        return self.output(out)

    def forward(self, first, late, prefix):
        return self.decode(*self.encode(first, late), prefix)

    @torch.no_grad()
    def generate(self, memory, mask, limit=40):
        ids = mask.new_full((mask.size(0), 1), 1, dtype=torch.long)
        finished = mask.new_zeros(mask.size(0))
        for _ in range(limit):
            token = self.decode(memory, mask, ids)[:, -1].argmax(-1)
            ids = torch.cat((ids, token.unsqueeze(1)), 1)
            finished |= token.eq(2)
            if finished.all():
                break
        return ids[:, 1:]


class RecurrentModel(TextModel):
    """Standalone graph + associative memory + GRU. No Transformer layers."""

    def __init__(self, vocab, hidden=176):
        nn.Module.__init__(self)
        self.kind = "recurrent"
        self.embedding = nn.Embedding(vocab, D, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(MAX_POS, D) * 0.55)
        self.encoder = Graph()
        self.value = nn.Linear(5 * D, D, bias=False)
        self.init = nn.Linear(D, hidden)
        self.decoder = nn.GRU(D, hidden, batch_first=True)
        self.query = nn.Linear(hidden, D)
        self.readout = nn.Sequential(nn.Linear(hidden + D, D), nn.GELU(), nn.LayerNorm(D))
        self.output = nn.Linear(D, vocab)

    def observe(self, text, state=None, associative=True, **options):
        if text.size(1) > MAX_POS:
            raise ValueError(f"Limit is {MAX_POS} pieces per input")
        n = text.size(1)
        raw = self.embedding(text)
        key = F.normalize(raw, dim=-1)
        x = raw + self.pos[:n]
        slots, table = (None, None) if state is None else state
        if associative and table is not None:
            x = x + key @ table
        nodes, mask, slots = self.encoder(x, text.eq(0), slots, **options)
        # Bind a token to the content around it. Shared across all positions, no parser.
        z = F.pad(x.masked_fill(text.eq(0).unsqueeze(-1), 0), (0, 0, 2, 2))
        value = self.value(torch.cat([z[:, i : i + n] for i in range(5)], -1))
        delta = key.transpose(1, 2) @ value
        table = delta if table is None else table + delta
        return nodes, mask, (slots, table)

    def _initial(self, memory, mask):
        valid = (~mask).unsqueeze(-1)
        return self.init((memory * valid).sum(1) / valid.sum(1)).tanh().unsqueeze(0)

    def _read(self, memory, mask, hidden):
        logits = self.query(hidden) @ memory.transpose(1, 2) / math.sqrt(D)
        weights = logits.masked_fill(mask[:, None, :], -torch.inf).softmax(-1)
        out = self.readout(torch.cat((hidden, weights @ memory), -1))
        return self.output(out)

    def decode(self, memory, mask, prefix):
        hidden, _ = self.decoder(self.embedding(prefix), self._initial(memory, mask))
        return self._read(memory, mask, hidden)

    @torch.no_grad()
    def generate(self, memory, mask, limit=40):
        # Consume only the last output token and carry the GRU state.
        state = self._initial(memory, mask)
        token = mask.new_full((mask.size(0), 1), 1, dtype=torch.long)
        finished = mask.new_zeros(token.shape)
        result = []
        for _ in range(limit):
            hidden, state = self.decoder(self.embedding(token), state)
            token = self._read(memory, mask, hidden).argmax(-1)
            result.append(token)
            finished |= token.eq(2)
            if finished.all():
                break
        return torch.cat(result, dim=1)


def make_model(kind, vocab):
    if kind == "recurrent":
        return RecurrentModel(vocab)
    if kind not in ("graph", "dense"):
        raise ValueError(kind)
    return TextModel(kind, vocab)
