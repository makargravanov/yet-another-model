"""Atomic CPU-training recovery state, separate from inference checkpoints."""
import hashlib
import json
import os
from pathlib import Path

import torch

ENGINE_FILES = ("train.py", "recovery.py", "common.py", "lex.py", "hybrid.py", "models.py",
                "stencil.py", "perturb.py", "recursive_controller.py")


def engine_id():
    home=Path(__file__).parent
    h=hashlib.sha256()
    for name in ENGINE_FILES:
        h.update(name.encode())
        h.update((home/name).read_bytes())
    return h.hexdigest()


class Recovery:
    """One writer; caller must never launch a second job for the same run."""

    def __init__(self, path, config):
        self.path=path/"resume.pt"
        self.events=path/"events.jsonl"
        self.config=config

    def load(self):
        if not self.path.is_file():
            return None
        saved=torch.load(self.path,map_location="cpu",weights_only=True)
        if saved["config"]!=self.config or not 1<=saved["step"]<=self.config["steps"]:
            raise ValueError("Recovery checkpoint/config mismatch")
        return saved

    def trim_events(self, completed):
        if not self.events.is_file():
            return
        kept=[]
        for line in self.events.read_text(encoding="utf-8").splitlines():
            try:
                event=json.loads(line)
            except json.JSONDecodeError:
                continue  # possible interruption mid-line
            if event.get("event")=="start" or event.get("step",0)<=completed:
                kept.append(line+"\n")
        tmp=self.events.with_suffix(".tmp")
        tmp.write_text("".join(kept),encoding="utf-8")
        os.replace(tmp,self.events)

    def save(self, step, model, opt, counters, best):
        state=dict(config=self.config,step=step,model=model.state_dict(),
                   optimizer=opt.state_dict(),torch_rng=torch.get_rng_state(),
                   counters=counters,best=best)
        tmp=self.path.with_suffix(".tmp")
        torch.save(state,tmp)
        os.replace(tmp,self.path)
