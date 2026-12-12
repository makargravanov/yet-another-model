"""An input-dependent, genuinely early-exiting reader over v14's recurrent memory."""

import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
V14 = ROOT.parent / "v14"
sys.path.insert(0, str(V14))
from memory import MEM, DeltaLM

# isort: split
from corpus import Alphabet

MAX_READS = 5


class AdaptiveLM(DeltaLM):
    def __init__(self, vocab, policy="adaptive"):
        super().__init__(vocab)
        self.policy = policy
        self.limit = MAX_READS
        self.offset = 0.0
        self.force = None
        if policy == "adaptive":
            self.halt = nn.Linear(2 * MEM, 1, bias=False)
            nn.init.zeros_(self.halt.weight)
            self.bias = nn.Parameter(torch.tensor([-0.15, 0.45, 0.6, 0.8]))
        elif policy != "fixed":
            raise ValueError(policy)

    def decision(self, q, msg, step):
        # No gradient shortcut from the cost into the memory or the GRUs.
        features = torch.cat((q.detach(), msg.detach().abs()), -1)
        return self.halt(features).squeeze(-1) + self.bias[step - 1] + self.offset

    def iterate(self, q, k, read, bank, step):
        if bank is None:
            msg = torch.zeros_like(q)
        else:
            address = k if step == 1 else F.normalize(k + self.refine(q), dim=-1)
            msg = read * torch.matmul(address.unsqueeze(-2), bank).squeeze(-2)
        q = self.norm(q + self.update(torch.cat((q, msg), -1)).tanh())
        return q, msg

    def read_memory(self, q, k, read, bank, trace):
        if self.force is not None or self.policy == "fixed":
            n = self.force if self.force is not None else 2
            for step in range(1, n + 1):
                q, _ = self.iterate(q, k, read, bank, step)
            if trace is not None:
                trace["depth"] = torch.full(q.shape[:-1], n, dtype=torch.long, device=q.device)
            return q
        if self.training:
            return self.dense(q, k, read, bank, trace)
        return self.early_exit(q, k, read, bank, trace)

    def dense(self, q, k, read, bank, trace):
        """Hard first crossing forward. A differentiable hazard surrogate trains the controller."""
        remaining = torch.ones_like(q[..., 0])
        active = torch.ones_like(remaining, dtype=torch.bool)
        chosen = torch.zeros_like(q)
        depth = torch.zeros_like(remaining, dtype=torch.long)
        mean = torch.zeros_like(remaining)
        for step in range(1, self.limit + 1):
            q, msg = self.iterate(q, k, read, bank, step)
            if step == self.limit:
                stop = active
                weight = remaining
            else:
                logit = self.decision(q, msg, step)
                stop = active & (logit >= 0)
                weight = remaining * logit.sigmoid()
            # dL/dq follows just the selected exit. dL/dlogit uses the soft probabilities.
            factor = stop.float() + (weight - weight.detach())
            chosen = chosen + q * factor.unsqueeze(-1)
            depth = depth + active.long()
            mean = mean + remaining
            remaining = remaining - weight
            active = active & ~stop
        if trace is not None:
            trace.update(depth=depth, expected=mean)
        return chosen

    def early_exit(self, q, k, read, bank, trace):
        """Only live positions are passed through another read. No unused deeper candidates."""
        shape = q.shape
        if shape[0] == 1 and shape[1] == 1:
            for step in range(1, self.limit + 1):
                q, msg = self.iterate(q, k, read, bank, step)
                if step == self.limit or self.decision(q, msg, step).item() >= 0:
                    if trace is not None:
                        trace["depth"] = torch.full(shape[:2], step, dtype=torch.long, device=q.device)
                    return q
        q = q.flatten(0, 1)
        k = k.flatten(0, 1)
        read = read.flatten(0, 1)
        if bank is not None:
            bank = bank.flatten(0, 1)
        idx = torch.arange(len(q), device=q.device)
        out = torch.empty_like(q)
        depth = torch.empty_like(idx)
        for step in range(1, self.limit + 1):
            q, msg = self.iterate(q, k, read, bank, step)
            if step == self.limit:
                out[idx] = q
                depth[idx] = step
                break
            stop = self.decision(q, msg, step) >= 0
            done = idx[stop]
            out[done] = q[stop]
            depth[done] = step
            live = ~stop
            idx = idx[live]
            if idx.numel() == 0:
                break
            q, k, read = q[live], k[live], read[live]
            if bank is not None:
                bank = bank[live]
        if trace is not None:
            trace["depth"] = depth.reshape(shape[:-1])
        return out.reshape(shape)


def initialize(seed, policy):
    ck = torch.load(V14 / f"v14-balanced-{seed}.pt", map_location="cpu", weights_only=True)
    alpha = Alphabet(ck["alphabet"])
    net = AdaptiveLM(alpha.size, policy)
    missing, extra = net.load_state_dict(ck["weights"], strict=False)
    assert not extra and set(missing) == ({"bias", "halt.weight"} if policy == "adaptive" else set())
    return net, alpha


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    alpha = Alphabet(ck["alphabet"])
    net = AdaptiveLM(alpha.size, ck["policy"])
    net.load_state_dict(ck["weights"])
    return net.eval(), alpha
