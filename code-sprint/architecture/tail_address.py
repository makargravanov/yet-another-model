"""Post hoc mechanistic probe; the injected prefix length is an oracle boundary."""
import argparse
import json
from pathlib import Path
import sys

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture import tail_stress as stress
from architecture.common import fingerprint
from benchmark.evaluate import read_jsonl

PREFIX = 32


class OffsetTape:
    """Expose the frozen interface, altering only the prompt coordinate."""
    def __init__(self, base, filler, *, compensate):
        self.base = base
        self.decode = base.decode
        self.prefix = filler.repeat(PREFIX // len(filler))
        self.compensate = compensate
        self.observed = []

    def encode(self, prompts):
        tape = self.base.encode(prompts)
        x = self.prefix.expand(len(prompts), -1)
        if self.compensate:
            if not torch.equal(prompts[:, 1:1+PREFIX], x):
                raise ValueError("Expected the known 32-token prefix")
            shifted = tape[-1]
        else:
            # Measure the identical displacement, without feeding any of the
            # extra keys, values, mask or pooled summary to the decoder.
            padded = torch.cat((prompts[:, :1], x, prompts[:, 1:]), dim=1)
            shifted = self.base.encode(padded)[-1]
        gap = shifted[..., PREFIX:PREFIX+1] - shifted[..., :1]
        self.observed.extend(gap.flatten().tolist())
        offset = -gap if self.compensate else gap
        return (*tape[:-1], tape[-1] + offset)


def run(seed, baseline, candidate, out, local):
    torch.set_num_threads(1)
    prior = json.loads((stress.HERE / f"tail_validation_{seed}.json").read_text())
    if fingerprint(stress.VALIDATION) != prior["settings"]["fingerprints"]["val"]:
        raise ValueError("Unexpected validation data")
    tasks = {i: row for i, row in read_jsonl(stress.VALIDATION).items() if row["suite"] != "repair"}
    inputs = [(uid, row["prompt"]) for uid, row in tasks.items()]
    report = dict(seed=seed, status="post hoc, known length, validation only", prefix=PREFIX)
    for kind, folder in (("stencil", baseline), (stress.tail.MODEL, candidate)):
        model, vocab, info = stress.check_run(folder, kind, seed, prior["settings"])
        ref = prior[kind]
        if info["checkpoint_sha256"] != ref["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed after the stress probe")
        previous = {}
        for variant in ("clean", "prefix32"):
            source = local / f"{kind}-{seed}-{variant}.jsonl"
            if fingerprint(source) != ref["variants"][variant]["local_details_sha256"]:
                raise ValueError("Stress predictions changed")
            previous[variant] = read_jsonl(source)
        report[kind] = dict(checkpoint_sha256=info["checkpoint_sha256"])
        ticks = []
        for label, amount in (("compensated_prefix", PREFIX), ("displaced_clean", 0)):
            probe = OffsetTape(model, stress.block(vocab), compensate=bool(amount))
            preds, timing = stress.decode(probe, vocab, inputs, amount)
            path = local / f"{kind}-{seed}-{label}.jsonl"
            records, metrics = stress.score(tasks, preds, timing, path)
            for variant, original in previous.items():
                metrics["vs_"+variant] = stress.paired(original, records)
            report[kind][label] = metrics
            ticks.append(probe.observed)
            print(seed, kind, label, metrics["passed"], metrics["vs_clean"], flush=True)
        a, b = ticks
        if not (a == b and len(a) == len(inputs)):
            raise ValueError("Source displacement mismatch")
        report[kind]["ticks"] = dict(mean=sum(a)/len(a), minimum=min(a), maximum=max(a))
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=(17, 83), required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--local", type=Path, default=stress.HERE / "runs/tail-stress")
    run(**vars(p.parse_args()))

