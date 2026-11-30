"""Existing recurrent controller with a compact grammar production decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from controller import Controller, MAX_TOKENS, WORDS, tokenize
from fixtures import Event
from grammar import MAX_BODY, MAX_RESULT, Node, Prefix


CORE = 384
BASE_BUDGET = 820_395


def encode_event(event, message):
    if event == Event.TASK:
        goal, result = message.split("\n", 1)
        return tokenize(goal) + tokenize(result)
    if event == Event.SOURCE:
        words = list(WORDS.finditer(message))
        if len(words) > MAX_TOKENS:
            message = message[:words[MAX_TOKENS - 1].end()]
    return tokenize(message) + [0] * MAX_TOKENS


class ProgramController(Controller):
    def __init__(self):
        super().__init__()
        self.body_context = nn.Linear(CORE, 48)
        self.result_context = nn.Linear(32, 48)
        self.production_embedding = nn.Embedding(len(Node), 24, padding_idx=Node.PAD)
        self.program_decoder = nn.GRU(72, 64, batch_first=True)
        self.productions = nn.Linear(64, len(Node))
        assert sum(parameter.numel() for parameter in self.parameters()) <= BASE_BUDGET

    def initial_state(self, batch_size):
        return self.position.new_zeros(batch_size, CORE + 32)

    def observe(self, state, event, tokens, steps=2):
        main, result = tokens.split(MAX_TOKENS, dim=-1)
        core = super().observe(state[..., :CORE], event, main, steps)
        result_tokens = self.embedding(result).sum(dim=-2)
        memory = torch.where(event[:, None].eq(Event.TASK), result_tokens, state[..., CORE:])
        return torch.cat((core, memory), dim=-1)

    def decisions(self, state):
        return super().decisions(state[..., :CORE])

    def contexts(self, state):
        return (
            self.body_context(self.output_norm(state[..., :CORE])).tanh(),
            self.result_context(state[..., CORE:]).tanh(),
        )

    def teacher(self, context, labels):
        start = labels.new_full((labels.shape[0], 1), Node.START)
        previous = torch.cat((start, labels[:, :-1]), dim=1)
        inputs = torch.cat((self.production_embedding(previous), context[:, None].expand(-1, previous.shape[1], -1)), dim=-1)
        features, _ = self.program_decoder(inputs, F.pad(context, (0, 16)).unsqueeze(0))
        return self.productions(features)

    def fragment(self, context, kind, budget):
        hidden = F.pad(context, (0, 16)).unsqueeze(0)
        prefix = Prefix(kind, budget)
        previous = torch.tensor([[Node.START]], device=context.device)
        while prefix.pending:
            inputs = torch.cat((self.production_embedding(previous), context[:, None]), dim=-1)
            features, hidden = self.program_decoder(inputs, hidden)
            choices = list(prefix.allowed())
            token = choices[int(self.productions(features)[0, 0, choices].argmax())]
            prefix.append(token)
            previous = previous.new_full((1, 1), token)
        return prefix.nodes

    def generate_program(self, state):
        body, result = self.contexts(state)
        return self.fragment(body, "block", MAX_BODY), self.fragment(result, "number", MAX_RESULT)
