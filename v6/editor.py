"""One-subtree edits and grammar-constrained sampling with shared weights."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from grammar import LOOPS, MAX_BODY, MAX_DEPTH, MAX_RESULT, RULES, Node, Prefix
from policy import ProgramController


@dataclass(frozen=True)
class Site:
    start: int
    end: int
    kind: str
    scope: int
    depth: int
    children: tuple


def sites(tokens, kind="block"):
    result = []

    def visit(cursor, kind, scope, depth):
        start = cursor
        result.append(None)
        node = tokens[cursor]
        child_scope = scope + int(node in LOOPS)
        children = []
        cursor += 1
        for child in RULES[kind][node]:
            children.append(cursor)
            cursor = visit(cursor, child, child_scope, depth - 1)
        result[start] = Site(start, cursor, kind, scope, depth, tuple(children))
        return cursor

    if visit(0, kind, 0, MAX_DEPTH) != len(tokens):
        raise ValueError("Trailing productions in tree")
    return result


def changes(current, gold):
    left, right = sites(current), sites(gold)

    def visit(i, j):
        if current[i] == gold[j]:
            for a, b in zip(left[i].children, right[j].children, strict=True):
                yield from visit(a, b)
        elif i:
            yield left[i], gold[j:right[j].end]

    return list(visit(0, 0))


def replace_subtree(body, site, replacement):
    new_body = (*body[:site.start], *replacement, *body[site.end:])
    prefix = Prefix("block", MAX_BODY)
    for token in new_body:
        prefix.append(token)
    if prefix.pending:
        raise ValueError("Incomplete edited tree")
    return new_body


def choose(scores, temperature, generator, limit=6):
    if temperature == 0:
        return int(scores.argmax())
    values, indices = scores.topk(min(limit, scores.numel()))
    sampled = torch.multinomial((values / temperature).softmax(-1), 1, generator=generator)
    return int(indices[sampled])


class EditController(ProgramController):
    """Reuse the proposal GRU to encode edit positions and decode replacement trees."""

    def features(self, context, previous):
        embedded = self.production_embedding(previous)
        inputs = torch.cat((embedded, context[:, None].expand(-1, previous.shape[1], -1)), dim=-1)
        features, _ = self.program_decoder(inputs, F.pad(context, (0, 16)).unsqueeze(0))
        return features

    def pointers(self, context, current):
        features = self.features(context, current)
        logits = torch.einsum("bnh,bh->bn", features, F.pad(context, (0, 16))) / 8
        mask = current.ne(Node.PAD)
        mask[:, 0] = False
        return logits.masked_fill(~mask, -1e9), features

    def replacement_context(self, context, features):
        return (context + 0.25 * features[..., :48]).clamp(-1, 1)

    def sample(self, context, kind, budget, temperature, generator, *, scope=0, depth=MAX_DEPTH):
        hidden = F.pad(context, (0, 16)).unsqueeze(0)
        prefix = Prefix(kind, budget, scope=scope, depth=depth)
        previous = torch.tensor([[Node.START]], device=context.device)
        while prefix.pending:
            inputs = torch.cat((self.production_embedding(previous), context[:, None]), dim=-1)
            features, hidden = self.program_decoder(inputs, hidden)
            choices = list(prefix.allowed())
            token = choices[choose(self.productions(features)[0, 0, choices], temperature, generator)]
            prefix.append(token)
            previous = previous.new_full((1, 1), token)
        return tuple(prefix.nodes)

    def program(self, state, temperature, generator):
        body, result = self.contexts(state)
        return (
            self.sample(body, "block", MAX_BODY, temperature, generator),
            self.sample(result, "number", MAX_RESULT, temperature, generator),
        )

    def local_edit(self, state, program, temperature, generator):
        body, result = program
        if len(body) < 2:
            return program, None
        context, _ = self.contexts(state)
        current = torch.tensor([body], device=state.device)
        logits, features = self.pointers(context, current)
        position = 1 + choose(logits[0, 1:], temperature, generator, limit=10)
        site = sites(body)[position]
        budget = MAX_BODY - len(body) + site.end - site.start
        localized = self.replacement_context(context, features[:, position])
        piece = self.sample(localized, site.kind, budget, temperature, generator, scope=site.scope, depth=site.depth)
        original = body[site.start:site.end]
        if piece == original:
            allowed = Prefix(site.kind, budget, scope=site.scope, depth=site.depth).allowed()
            children = RULES[site.kind][original[0]]
            alternatives = [node for node in allowed if node != original[0] and RULES[site.kind][node] == children]
            if alternatives:
                start = current.new_full((1, 1), Node.START)
                scores = self.productions(self.features(localized, start))[0, 0, alternatives]
                piece = (alternatives[choose(scores, temperature, generator)], *original[1:])
        return (replace_subtree(body, site, piece), result), site
