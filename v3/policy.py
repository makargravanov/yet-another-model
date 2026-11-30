"""A recurrent AST production decoder plus the v2 text head for reports."""

import ast

import libcst as cst
import torch
from torch import nn

from controller import Controller, LEFT, MAX_TOKENS, RIGHT, VOCAB
from fixtures import Event
from grammar import INNER_NODES, OUTER_NODES, Node, Prefix, build_tree


class TreeController(Controller):
    def __init__(self):
        super().__init__()
        self.shape_tokens = nn.Embedding(VOCAB, 4, padding_idx=0)
        nn.init.zeros_(self.shape_tokens.weight)
        self.outer_init = nn.Linear(8 + 2 + 4, 80)
        self.inner_init = nn.Linear(3 + 2, 80)
        self.production_embedding = nn.Embedding(len(Node), 24, padding_idx=Node.PAD)
        self.tree_decoder = nn.GRU(104, 80, batch_first=True)
        self.productions = nn.Linear(80, len(Node))

    def initial_state(self, batch_size):
        return self.position.new_zeros(batch_size, 388)

    def observe(self, state, event, tokens, steps=2):
        message, directive = tokens.split(MAX_TOKENS, dim=-1)
        recurrent = super().observe(state[..., :384], event, message, steps)
        logits = 4 * self.shape_tokens(directive).sum(dim=-2)
        shape = torch.where(event[:, None].eq(Event.TASK), logits, self.shapes(state))
        return torch.cat((recurrent, shape), dim=-1)

    def decisions(self, state):
        return super().decisions(state[..., :384])

    def intents(self, state):
        return super().intents(state[..., :384])

    def decoder_context(self, state, mode):
        return super().decoder_context(state[..., :384], mode)

    def shapes(self, state):
        return state[..., 384:]

    def tree_contexts(self, state):
        family, mode, offset, style = (scores.softmax(-1) for scores in self.intents(state))
        shape = self.shapes(state).softmax(-1)
        outer = self.outer_init(torch.cat((offset, style, shape), dim=-1)).tanh()
        inner = self.inner_init(torch.cat((family, mode), dim=-1)).tanh()
        return outer, inner

    def tree_teacher(self, context, labels):
        start = labels.new_full((labels.shape[0], 1), Node.START)
        previous = torch.cat((start, labels[:, :-1]), dim=1)
        embedded = self.production_embedding(previous)
        inputs = torch.cat((embedded, context[:, None].expand(-1, previous.shape[1], -1)), dim=-1)
        results, _ = self.tree_decoder(inputs, context.unsqueeze(0))
        return self.productions(results)

    def generate_fragment(self, context, prefix, constrained):
        hidden = context.unsqueeze(0)
        previous = torch.tensor([[Node.START]], device=context.device)
        for _ in range(prefix.max_nodes):
            embedded = self.production_embedding(previous)
            result, hidden = self.tree_decoder(torch.cat((embedded, context[:, None]), dim=-1), hidden)
            scores = self.productions(result)[0, 0]
            if constrained:
                choices = prefix.allowed()
                token = choices[int(scores[list(choices)].argmax())]
            else:
                token = int(scores.argmax())
            prefix.append(token)
            if not prefix.pending:
                return prefix.nodes
            previous = previous.new_full((1, 1), token)
        raise ValueError("AST node budget exhausted")

    def generate_tree(self, state, *, constrained=True):
        outer_state, inner_state = self.tree_contexts(state)
        outer = self.generate_fragment(
            outer_state, Prefix(hole=True, max_nodes=OUTER_NODES, max_depth=3), constrained,
        )
        inner = self.generate_fragment(
            inner_state, Prefix(root=False, max_nodes=INNER_NODES, max_depth=2), constrained,
        )
        hole = outer.index(Node.HOLE)
        return [*outer[:hole], *inner, *outer[hole + 1:]]


def apply_tree(model, state, references, repo, file, slot):
    nodes = model.generate_tree(state)
    tree = build_tree(nodes, references[LEFT], references[RIGHT])
    text = ast.unparse(tree)
    repo.replace_body(file, slot, cst.parse_module(text + "\n").body)
    copied = [node for node in nodes if node in (Node.LEFT, Node.RIGHT)]
    trace = "[ast] " + " ".join(node.name for node in nodes)
    return f"{trace}\n{text}", copied
