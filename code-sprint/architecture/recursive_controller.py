"""Chunk recurrence with a shared causal Transformer block."""
import torch
from torch import nn

from .models import TransformerBlock, parameter_count


class RecursiveController(nn.Module):
    """Reuse the block twice within each chunk, and carry one summary between chunks.

    The partial chunk is cached as embeddings and replayed on each decode
    token. No future token influences an earlier output or the prior carry.
    """
    def __init__(self, width, inner, dropout, chunk_size=16, *, heads=4):
        super().__init__()
        self.chunk_size = chunk_size
        self.block = TransformerBlock(width, inner, dropout, decoder=False, rotary=True, heads=heads)

    def forward(self, inputs, state):
        if isinstance(state, torch.Tensor):
            carry, partial = state.transpose(0, 1), inputs[:, :0]
        else:
            carry, partial = state
        prefix_length = partial.shape[1]
        tokens = torch.cat((partial, inputs), dim=1)
        outputs = []
        for chunk in tokens.split(self.chunk_size, dim=1):
            h = torch.cat((carry, chunk), dim=1)
            mask = torch.ones(h.shape[1], h.shape[1], device=h.device, dtype=torch.bool).tril()
            for _ in range(2):
                h, _ = self.block(h, mask)
            outputs.append(h[:, 1:])
            if chunk.shape[1] == self.chunk_size:
                carry, partial = h[:, -1:], inputs[:, :0]
            else:
                partial = chunk
        return torch.cat(outputs, dim=1)[:, prefix_length:], (carry, partial)


def replace_controller(model, width, dropout):
    """Keep the original Dual encoder, address heads, update GRU and output head."""
    budget = parameter_count(model.controller)
    with torch.random.fork_rng(devices=[]):
        base = parameter_count(RecursiveController(width, 1, dropout))
    inner = 1 + round((budget - base) / (2 * width + 1))
    model.controller = RecursiveController(width, inner, dropout)
    return model
