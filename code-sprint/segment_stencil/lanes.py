"""Separate prompt and retrieval lanes, with the original Stencil parameterization."""
import torch

from architecture.lex import BYTE_START, EOS, PAD, Vocabulary
from architecture.models import build as original_build, clock_ticks
from architecture.stencil import StencilMemory
from broad_mix.retrieval_prepare import NOTE


MARK = "\x1e"  # ASCII record separator; reserved by preflight, encoded as a single byte.
MARK_ID = BYTE_START + ord(MARK)
PLAIN, SPLIT = "marked", "segmented"


class MarkedVocabulary(Vocabulary):
    """Keep the original prompt hash, slots and target IDs, compress only the source separator."""
    def encode_source(self, prompt, bindings):
        if MARK in prompt or prompt.count(NOTE) > 1:
            raise ValueError("Ambiguous lane boundary")
        if NOTE not in prompt:
            return super().encode_source(prompt, bindings)
        request, hint = prompt.split(NOTE)
        if not request or not hint:
            raise ValueError("Both lanes must be nonempty")
        marked = super().encode_source(request + MARK + hint, bindings)
        if marked.count(MARK_ID) != 1:
            raise ValueError("This tokenizer did not encode the single reserved byte")
        return marked


class SegmentedStencil(StencilMemory):
    def isolated_source(self, prompts, boundary):
        # RS closes the request as EOS. The actual EOS closes the hint.
        # Guard with a gap as wide as the widest *single* stencil reach;
        # invalid cells are zeroed anew before each local layer, so a signal
        # can never leak back across the seam through an intermediate cell.
        gap = max(op.right for op in (self.source1, self.source2))
        hint = (boundary.cumsum(1) > 0) & ~boundary
        request = prompts.ne(PAD) & ~hint
        source = prompts.masked_fill(boundary, EOS)
        columns = torch.arange(source.size(1), device=source.device) + gap * hint
        padded = source.new_full((len(source), source.size(1) + gap), PAD)
        padded.scatter_(1, columns, source)
        valid = padded.ne(PAD)
        h = self.drop(self.embedding(padded))
        h = self.source1(h, valid)[0]
        h = self.source2(h, valid)[0]
        h = h.gather(1, columns[..., None].expand(-1, -1, h.size(-1)))
        return self.tape_norm(h), request

    def encode(self, prompts):
        boundary = prompts.eq(MARK_ID)
        if not boundary.any():
            return super().encode(prompts)
        if (boundary.sum(1) > 1).any():
            raise ValueError("Multiple lane markers")
        h, request = self.isolated_source(prompts, boundary)
        pooled = (h * request[..., None]).sum(1) / request.sum(1, keepdim=True)
        keys, values = self.key_value(h).chunk(2, dim=-1)
        address = clock_ticks(self.source_rate, h, "paced").transpose(1, 2)
        return (keys.transpose(1, 2), values, prompts.ne(PAD)[:, None],
                self.global_context(pooled)[:, None], address, request[:, None])

    def decode(self, memory, prefixes, state=None, *, expose_positions=False):
        if len(memory) == 5:
            return super().decode(memory, prefixes, state, expose_positions=expose_positions)
        keys, values, valid, summary, address, request = memory
        h = self.drop(self.embedding(prefixes)) + summary
        history = []
        layers = zip(self.local, self.queries, self.project_reads)
        for i, (local, query, mix) in enumerate(layers):
            h, cache = local(h, previous=state[i] if state is not None else None)
            history.append(cache)
            if i == 0:
                position = clock_ticks(self.target_rate, h, "paced")
                if state is not None:
                    position = position + state[2]
                # Same learned request clock as Stencil. On layer 2, all hint
                # tokens compete by content under the *same* softmax.
                penalty = (0.25 * (address - position).abs()).masked_fill(~request, 0)
            score = (query(h) @ keys) * (keys.size(1) ** -0.5) - penalty
            allowed = request if i == 0 else valid
            read = score.masked_fill(~allowed, -torch.inf).softmax(-1) @ values
            h = h + self.drop(mix(read))
        logits = self.project(h + self.mlp(h))
        if expose_positions:
            return logits, address.squeeze(1), position.squeeze(-1)
        return logits, (*history, position[:, -1:])


def build(kind, vocab, width=128, dropout=0.0):
    if kind == PLAIN:
        return original_build("stencil", vocab, width, dropout)
    if kind != SPLIT:
        raise ValueError(f"Unknown lane experiment: {kind}")
    # Reuse the repository's parameter budget and exact initial RNG stream.
    with torch.random.fork_rng(devices=[]):
        inner = original_build("stencil", vocab, width, dropout).mlp[1].out_features
    return SegmentedStencil(vocab, width, inner, dropout)

