"""One character interface with an optional, causal word-indexed shortcut."""
import re

import torch
from torch import nn
from torch.nn import functional as F


OFFSETS = (0, 1, 2, 4)
MODES = {"gru": (), "now": (0,), "later": (1, 2, 3)}


def links(text):
    """Previous matching key -> snapshot at a completed word boundary.

    Return zero for missing edges and one-based source indices otherwise.
    A token is only complete after its first separator has arrived. Read the
    previous version before registering the new one. Do not look beyond it
    for an older version if the most recent version is still incomplete.
    """
    last, boundaries = {}, []
    edges = [[0] * len(OFFSETS)] * len(text)
    for match in re.finditer(r"\w+(?=\W)", text):
        key, end = match.group(), match.end()
        if key in last:
            prev = last[key]
            edges[end] = [boundaries[prev + d] + 1 if prev + d < len(boundaries) else 0
                          for d in OFFSETS]
        last[key] = len(boundaries)
        boundaries.append(end)
    return edges


class WordMemory(nn.Module):
    """Same two character GRUs in all arms. No pretrained weights or parser."""
    def __init__(self, vocabulary, width=64):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, width)
        self.encode = nn.GRU(width, width, batch_first=True)
        self.decode = nn.GRU(width, width, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocabulary)
        # Shared controls: the GRU bypasses these; 'now' has one source.
        self.gate = nn.Linear(width * 2, width)
        self.mix = nn.Linear(width, len(OFFSETS))

    def message(self, hidden, edges, mode):
        columns = MODES[mode]
        source = edges[:, :, columns]
        batch = torch.arange(hidden.size(0))[:, None, None]
        candidates = F.pad(hidden, (0, 0, 1, 0))[batch, source]
        if len(columns) == 1:
            return candidates.squeeze(2)
        logits = self.mix(hidden)[:, :, columns].masked_fill(source == 0, -1e9)
        return (candidates * logits.softmax(-1).unsqueeze(-1)).sum(2)

    def forward(self, tokens, edges, mode):
        hidden, _ = self.encode(self.embedding(tokens))
        if mode != "gru":
            message = self.message(hidden, edges, mode)
            gate = self.gate(torch.cat((hidden, message), -1)).sigmoid()
            hidden = hidden + gate * message
        result, _ = self.decode(hidden)
        return self.output(self.norm(result))
