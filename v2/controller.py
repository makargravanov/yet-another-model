"""Recurrent policy and a byte decoder with four source copy positions."""

import hashlib
import re

import torch
from torch import nn
from torch.nn import functional as F


MAX_TOKENS = 80
WORDS = re.compile(r"[a-z_][a-z_0-9]*(?:\.py)?|[0-9]+|[^\s]", re.IGNORECASE)
VOCAB = 1024
ALPHABET = "\n" + "".join(chr(i) for i in range(32, 127))
PAD, BOS, EOS, LEFT, RIGHT, FUNCTION, FILE = range(7)
BYTE_START = 7
DECODE_VOCAB = BYTE_START + len(ALPHABET)
CODE_LIMIT = 80


def tokenize(message):
    words = WORDS.findall(message.lower())
    if len(words) > MAX_TOKENS:
        raise ValueError(f"Observation has {len(words)} tokens, maximum is {MAX_TOKENS}")
    ids = [
        1 + int.from_bytes(hashlib.blake2s(word.encode(), digest_size=4).digest(), "little") % (VOCAB - 1)
        for word in words
    ]
    return ids + [0] * (MAX_TOKENS - len(ids))


def target(text):
    """The teacher marks spans that point into the selected source."""
    pointers = {"<left>": LEFT, "<right>": RIGHT, "<function>": FUNCTION, "<file>": FILE}
    parts = re.findall(r"<(?:left|right|function|file)>|[\s\S]", text)
    return [pointers[part] if part in pointers else BYTE_START + ALPHABET.index(part) for part in parts] + [EOS]


class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, 32, padding_idx=0)
        self.position = nn.Parameter(torch.randn(MAX_TOKENS, 32) * 0.02)
        self.event_embedding = nn.Embedding(6, 16)
        self.conv = nn.Conv1d(32, 48, 5, padding=2)
        self.encoder = nn.Sequential(nn.Linear(48 * 9 + 16, 256), nn.LayerNorm(256), nn.Tanh())
        self.task_memory = nn.Linear(256, 128)
        self.memory_input = nn.Linear(128, 256, bias=False)
        self.ingest = nn.GRUCell(256, 256)
        self.slot_norm = nn.LayerNorm(64)
        self.slot_mix = nn.Linear(4, 4, bias=False)
        self.refine = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 64))
        self.output_norm = nn.LayerNorm(384)
        self.heads = nn.ModuleList(nn.Linear(384, size) for size in (5, 4, 3))
        self.intent_heads = nn.ModuleList(nn.Linear(384, size) for size in (3, 2, 8, 2))

        self.mode_embedding = nn.Embedding(2, 8)
        self.decoder_init = nn.Linear(384 + 8 + 15, 96)
        self.decoder_embedding = nn.Embedding(DECODE_VOCAB, 32, padding_idx=PAD)
        self.decoder = nn.GRU(32 + 96, 96, batch_first=True)
        self.characters = nn.Linear(96, DECODE_VOCAB)

    def initial_state(self, batch_size):
        return self.position.new_zeros(batch_size, 384)

    def observe(self, state, event, tokens, steps=2):
        mask = tokens.ne(0).unsqueeze(-1)
        inputs = (self.embedding(tokens) + self.position) * mask
        features = F.gelu(self.conv(inputs.transpose(1, 2)))
        features = features.masked_fill(~mask.transpose(1, 2), 0)
        pooled = features.reshape(tokens.shape[0], 48, 8, MAX_TOKENS // 8).amax(dim=-1).flatten(1)
        encoded = self.encoder(torch.cat((pooled, features.amax(dim=-1), self.event_embedding(event)), dim=-1))
        recurrent, memory = state.split((256, 128), dim=-1)
        memory = torch.where(event[:, None].eq(0), self.task_memory(encoded).tanh(), memory)
        slots = self.ingest(encoded + self.memory_input(memory), recurrent).reshape(-1, 4, 64)
        for _ in range(steps):
            normalized = self.slot_norm(slots)
            mixed = self.slot_mix(normalized.transpose(1, 2)).transpose(1, 2)
            slots = slots + 0.25 * self.refine(normalized + mixed)
        return torch.cat((slots.flatten(1), memory), dim=-1)

    def decisions(self, state):
        features = self.output_norm(state)
        return tuple(head(features) for head in self.heads)

    def intents(self, state):
        features = self.output_norm(state)
        return tuple(head(features) for head in self.intent_heads)

    def decoder_context(self, state, mode):
        intent = tuple(logits.softmax(dim=-1) for logits in self.intents(state))
        return self.decoder_init(torch.cat((self.output_norm(state), self.mode_embedding(mode), *intent), dim=-1)).tanh()

    def decode_teacher(self, state, mode, labels):
        context = self.decoder_context(state, mode)
        start = labels.new_full((labels.shape[0], 1), BOS)
        inputs = self.decoder_embedding(torch.cat((start, labels[:, :-1]), dim=1))
        inputs = torch.cat((inputs, context[:, None, :].expand(-1, inputs.shape[1], -1)), dim=-1)
        result, _ = self.decoder(inputs, context.unsqueeze(0))
        return self.characters(result)

    def generate(self, state, mode, copies):
        context = self.decoder_context(state, torch.tensor([mode], device=state.device))
        hidden = context.unsqueeze(0)
        current = torch.tensor([[BOS]], device=state.device)
        fragments = []
        used_copies = []
        for _ in range(CODE_LIMIT):
            inputs = torch.cat((self.decoder_embedding(current), context[:, None]), dim=-1)
            result, hidden = self.decoder(inputs, hidden)
            logits = self.characters(result)
            current = logits[..., EOS:].argmax(dim=-1) + EOS
            index = current.item()
            if index == EOS:
                return "".join(fragments), used_copies
            if index in copies:
                fragments.append(copies[index])
                used_copies.append(index)
            else:
                fragments.append(ALPHABET[index - BYTE_START])
        raise ValueError("Text decoder did not emit EOS within the output budget")
