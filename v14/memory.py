"""Recurrent language model with a learned address latch and delta-rule associative memory."""

import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "v13"
sys.path.insert(0, str(OLD))
from corpus import Alphabet
from networks import EMB, HID, MEM

KEY = 32
GROUPS = 12


@dataclass
class State:
    first: torch.Tensor | None = None
    second: torch.Tensor | None = None
    address: torch.Tensor | None = None
    table: torch.Tensor | None = None


class DeltaLM(nn.Module):
    """Keep the GRUs and readout of v13, replace the whole history lookup."""

    def __init__(self, vocab):
        super().__init__()
        self.emb = nn.Embedding(vocab, EMB)
        self.first = nn.GRU(EMB, HID, batch_first=True)
        self.query = nn.Linear(HID, MEM)
        self.update = nn.Linear(MEM * 2, MEM)
        self.norm = nn.LayerNorm(MEM)
        self.second = nn.GRU(HID + MEM, HID, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(HID), nn.Linear(HID, vocab))

        self.key = nn.Linear(EMB + HID, KEY, bias=False)
        self.value = nn.Linear(HID, MEM)
        self.gates = nn.Linear(HID, 2 + GROUPS)
        self.refine = nn.Linear(MEM, KEY, bias=False)
        nn.init.constant_(self.gates.bias[0], -1.0)
        nn.init.zeros_(self.refine.weight)

    @classmethod
    def from_prose(cls, seed):
        ck = torch.load(OLD / f"graph-{seed}.pt", map_location="cpu", weights_only=True)
        alpha = Alphabet(ck["alphabet"])
        net = cls(alpha.size)
        old = ck["weights"]
        shared = {name: old[name] for name in net.state_dict() if name in old}
        missing, extra = net.load_state_dict(shared, strict=False)
        assert not extra and set(missing) == {
            "key.weight",
            "value.weight",
            "value.bias",
            "gates.weight",
            "gates.bias",
            "refine.weight",
        }
        return net, alpha

    initial_state = State

    def scan(self, ids, state, links=True, trace=None):
        x = self.emb(ids)
        h, state.first = self.first(x, state.first)
        k = F.normalize(self.key(torch.cat((x, h), -1)), dim=-1)
        v = self.value(h)
        gates = self.gates(h).sigmoid()
        switch, read, write = gates.split((1, 1, GROUPS), -1)
        write = write.repeat_interleave(MEM // GROUPS, dim=-1)
        a, M = state.address, state.table
        if M is None:
            a = h.new_zeros(len(ids), KEY)
            M = h.new_zeros(len(ids), KEY, MEM)
        before = []
        for kt, vt, st, wt in zip(k.unbind(1), v.unbind(1), switch.unbind(1), write.unbind(1)):
            before.append(M)
            # Credit current information to the address retained from the prefix.
            error = vt - torch.bmm(a[:, None, :], M).squeeze(1)
            M = M + a[:, :, None] * (wt * error)[:, None, :]
            a = a + st * (kt - a)
        state.address, state.table = a, M
        q = self.query(h)
        bank = torch.stack(before, dim=1) if links else None
        q = self.read_memory(q, k, read, bank, trace)
        if trace is not None:
            trace.update(switch=switch, write=write, read=read, key=k)
        z, state.second = self.second(torch.cat((h, q), -1), state.second)
        return self.head(z)

    def forward(self, ids, links=True):
        return self.scan(ids, State(), links)

    def read_memory(self, q, k, read, bank, trace):
        for depth in range(2):
            if bank is not None:
                address = k if depth == 0 else F.normalize(k + self.refine(q), dim=-1)
                msg = read * torch.matmul(address.unsqueeze(-2), bank).squeeze(-2)
            else:
                msg = torch.zeros_like(q)
            q = self.norm(q + self.update(torch.cat((q, msg), -1)).tanh())
        return q

    @torch.inference_mode()
    def step(self, token, state, links=True):
        return self.scan(torch.tensor([[token]], device=self.emb.weight.device), state, links)[0, 0]


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["kind"] != "delta":
        from learn import load as old_load

        return old_load(path)
    alpha = Alphabet(ck["alphabet"])
    net = DeltaLM(alpha.size)
    net.load_state_dict(ck["weights"])
    return net.eval(), alpha
