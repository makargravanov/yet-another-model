"""Text encoder, recurrent latent state and structured action heads."""

import hashlib
import re

import torch
from torch import nn
from torch.nn import functional as F

from tasks import Action, Event, FILES, FUNCTIONS, OPERATORS


VOCAB_SIZE = 1024
MAX_TOKENS = 64
WORDS = re.compile(r"[a-z]+(?:\.py)?|[0-9]+|[^\s]", re.IGNORECASE)


def tokenize(text):
    words = WORDS.findall(text.lower())
    if len(words) > MAX_TOKENS:
        raise ValueError(f"Fixture observation exceeded {MAX_TOKENS} tokens")
    tokens = [
        1 + int.from_bytes(hashlib.blake2s(word.encode(), digest_size=4).digest(), "little") % (VOCAB_SIZE - 1)
        for word in words
    ]
    return tokens + [0] * (MAX_TOKENS - len(tokens))


class Controller(nn.Module):
    def __init__(self, width=64, slots=4):
        super().__init__()
        self.width = width
        self.slots = slots
        latent = width * slots
        self.embedding = nn.Embedding(VOCAB_SIZE, 32, padding_idx=0)
        self.position = nn.Parameter(torch.randn(MAX_TOKENS, 32) * 0.02)
        self.conv = nn.Conv1d(32, 48, kernel_size=5, padding=2)
        self.event_embedding = nn.Embedding(len(Event), 16)
        self.encode = nn.Sequential(nn.Linear(48 * 8 + 16, latent), nn.LayerNorm(latent), nn.Tanh())
        self.ingest = nn.GRUCell(latent, latent)
        self.slot_norm = nn.LayerNorm(width)
        self.slot_mix = nn.Linear(slots, slots, bias=False)
        self.think = nn.Sequential(nn.Linear(width, width * 2), nn.SiLU(), nn.Linear(width * 2, width))
        self.output_norm = nn.LayerNorm(latent)
        self.heads = nn.ModuleList(
            nn.Linear(latent, size) for size in (len(Action), len(FILES), len(FUNCTIONS), len(OPERATORS))
        )

    def initial_state(self, batch_size):
        return self.position.new_zeros(batch_size, self.slots * self.width)

    def observe(self, state, event, tokens):
        active = tokens.ne(0).unsqueeze(-1)
        sequence = (self.embedding(tokens) + self.position) * active
        features = F.gelu(self.conv(sequence.transpose(1, 2)))
        features = features.masked_fill(~active.transpose(1, 2), 0)
        pooled = features.reshape(tokens.shape[0], 48, 8, MAX_TOKENS // 8).amax(dim=-1).flatten(1)
        encoded = self.encode(torch.cat((pooled, self.event_embedding(event)), dim=-1))
        return self.ingest(encoded, state)

    def refine(self, state, steps):
        slots = state.reshape(-1, self.slots, self.width)
        for _ in range(steps):
            normalized = self.slot_norm(slots)
            mixed = self.slot_mix(normalized.transpose(1, 2)).transpose(1, 2)
            slots = slots + 0.25 * self.think(normalized + mixed)
        return slots.flatten(1)

    def decisions(self, state):
        features = self.output_norm(state)
        return tuple(head(features) for head in self.heads)
