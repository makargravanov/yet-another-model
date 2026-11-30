"""Recurrent policy with a typed decoder for program and reducer fragments."""

import ast

import libcst as cst
import torch
from torch import nn

from controller import Controller, LEFT, MAX_TOKENS, RIGHT, VOCAB
from fixtures import Event, functions
from grammar import INNER_SIZE, OUTER_SIZE, Node, Prefix, build_tree
from tasks import FILTERS


CORE = 384


class LoopController(Controller):
    def __init__(self):
        super().__init__()
        self.filter_tokens = nn.Embedding(VOCAB, len(FILTERS), padding_idx=0)
        nn.init.zeros_(self.filter_tokens.weight)
        self.outer_init = nn.Linear(8 + len(FILTERS), 80)
        self.inner_init = nn.Linear(5, 80)
        self.loop_embedding = nn.Embedding(len(Node), 24, padding_idx=Node.PAD)
        self.loop_decoder = nn.GRU(104, 80, batch_first=True)
        self.loop_productions = nn.Linear(80, len(Node))

    def initial_state(self, batch_size):
        return self.position.new_zeros(batch_size, CORE + len(FILTERS))

    def observe(self, state, event, tokens, steps=2):
        main, directive = tokens.split(MAX_TOKENS, dim=-1)
        core = super().observe(state[..., :CORE], event, main, steps)
        logits = 4 * self.filter_tokens(directive).sum(dim=-2)
        filters = torch.where(event[:, None].eq(Event.TASK), logits, self.filters(state))
        return torch.cat((core, filters), dim=-1)

    def decisions(self, state):
        return super().decisions(state[..., :CORE])

    def intents(self, state):
        return super().intents(state[..., :CORE])

    def decoder_context(self, state, mode):
        return super().decoder_context(state[..., :CORE], mode)

    def filters(self, state):
        return state[..., CORE:]

    def contexts(self, state):
        family, mode, offset, _ = (scores.softmax(-1) for scores in self.intents(state))
        filters = self.filters(state).softmax(-1)
        return (
            self.outer_init(torch.cat((offset, filters), dim=-1)).tanh(),
            self.inner_init(torch.cat((family, mode), dim=-1)).tanh(),
        )

    def tree_teacher(self, context, labels):
        start = labels.new_full((labels.shape[0], 1), Node.START)
        previous = torch.cat((start, labels[:, :-1]), dim=1)
        inputs = torch.cat((self.loop_embedding(previous), context[:, None].expand(-1, previous.shape[1], -1)), dim=-1)
        result, _ = self.loop_decoder(inputs, context.unsqueeze(0))
        return self.loop_productions(result)

    def fragment(self, context, kind, budget):
        hidden = context.unsqueeze(0)
        previous = torch.tensor([[Node.START]], device=context.device)
        prefix = Prefix(kind, budget, 7)
        while prefix.pending:
            inputs = torch.cat((self.loop_embedding(previous), context[:, None]), dim=-1)
            result, hidden = self.loop_decoder(inputs, hidden)
            choices = prefix.allowed()
            token = choices[int(self.loop_productions(result)[0, 0, list(choices)].argmax())]
            prefix.append(token)
            previous = previous.new_full((1, 1), token)
        return prefix.nodes

    def generate_tree(self, state):
        outer, inner = self.contexts(state)
        return self.fragment(outer, "program", OUTER_SIZE), self.fragment(inner, "reducer", INNER_SIZE)


def apply_tree(model, state, references, repo, file, slot, *, corrupt=False):
    function = functions(cst.parse_module(repo.sources[file]))[slot]
    parameter = function.params.params[0]
    annotation = parameter.annotation
    if annotation is None or cst.Module(()).code_for_node(annotation.annotation) != "list[int]":
        raise ValueError("The first argument must be a list of integers")
    outer, inner = model.generate_tree(state)
    tree = build_tree(outer, inner, references[LEFT], references[RIGHT])
    trace = "[ast] " + " ".join(node.name for node in (*outer, *inner))
    inject = corrupt and not getattr(repo, "injected_bad_patch", False)
    if inject:
        repo.injected_bad_patch = True
        original = tree.body[-1].value
        tree.body[-1].value = ast.BinOp(left=original, op=ast.Add(), right=ast.Constant(1))
        trace += "\n[injected] Added one to the first generated return value."
        ast.fix_missing_locations(tree)
    text = ast.unparse(tree)
    repo.replace_body(file, slot, cst.parse_module(text + "\n").body)
    if inject and repo.check(False)[0]:
        text = f"return {references[LEFT]}"
        trace += "\n[injected] Restored the faulty stub to ensure a failed public test."
        repo.replace_body(file, slot, cst.parse_module(text + "\n").body)
    copied = [LEFT, *[RIGHT for node in (*outer, *inner) if node == Node.LIMIT]]
    return f"{trace}\n{text}", copied
