"""Frozen-checkpoint diagnostic: token inflation vs unfamiliar input IDs.

None of these lossy source representations is used for model selection,
training, answer generation in the benchmark, or submitted as a solution.
"""
import argparse
import json
from pathlib import Path
from statistics import mean
from time import process_time

import torch

from architecture.common import fingerprint
from architecture.generate import generate, load
from architecture.lex import BYTE_START, LEXEME, Vocabulary
from benchmark.evaluate import individual, read_jsonl

MODES = {
    "original": ("raw", "repeat_first_byte", "one_byte"),
    "familiar": ("raw", "repeat_known", "force_bytes", "repeat_first_byte", "one_byte"),
}


class ProbeVocabulary(Vocabulary):
    """Override only prompt encoding. The decoder still uses the original IDs."""
    def __init__(self, base, group, mode):
        if base.symbols or mode not in MODES[group]:
            raise ValueError("use an unslotted control and a supported intervention")
        super().__init__(base.tokens)
        self.group, self.mode = group, mode

    def encode(self, text, bindings=None):
        output = []
        for i, part in enumerate(LEXEME.findall(text)):
            ids = super().encode(part)
            # Original: all unseen words. Familiar: just the first word.
            intervene = (part.isalpha() and part not in self.ids
                         if self.group == "original" else i == 0)
            if intervene and self.mode != "raw":
                byte_ids = [BYTE_START + b for b in part.encode("utf-8")]
                if self.mode == "repeat_known":
                    ids = [self.ids[part]] * len(byte_ids)
                elif self.mode == "force_bytes":
                    ids = byte_ids
                elif self.mode == "repeat_first_byte":
                    ids = byte_ids[:1] * len(byte_ids)
                elif self.mode == "one_byte":
                    ids = byte_ids[:1]
            output.extend(ids)
        return output


def compare(model, vocab, tasks, group):
    prompts = [{"id": uid, "prompt": task["prompt"]} for uid, task in tasks.items()]
    report = {}
    for mode in MODES[group]:
        probe = ProbeVocabulary(vocab, group, mode)
        lengths = [len(probe.encode(row["prompt"])) for row in prompts]
        if mode == "raw" and any(probe.encode(r["prompt"]) != vocab.encode(r["prompt"])
                                 for r in prompts):
            raise ValueError("source control changed tokenization")
        if mode == "force_bytes" and any(vocab.decode(probe.encode(r["prompt"])) != r["prompt"]
                                         for r in prompts):
            raise ValueError("byte fallback must preserve text exactly")
        start = process_time()
        predictions, _ = generate(model, probe, prompts)
        cpu = process_time() - start
        outputs = {r["id"]: r for r in predictions}
        passed = {r["id"] for r in individual(tasks, outputs) if r["passed"]}
        if mode == "raw":
            baseline, raw = passed, outputs
        report[mode] = dict(passed=len(passed), gains=len(passed - baseline),
                            losses=len(baseline - passed),
                            changed=sum(outputs[k]["code"] != raw[k]["code"] for k in tasks),
                            input_tokens=round(mean(lengths), 2), gen_cpu_s=round(cpu, 5))
        if mode == "force_bytes" and baseline - passed:
            uid = min(baseline - passed, key=lambda k: (len(tasks[k]["prompt"]), k))
            report[mode]["shortest_loss"] = dict(id=uid, prompt=tasks[uid]["prompt"],
                                                  raw=raw[uid]["code"], forced=outputs[uid]["code"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("architecture/runs"))
    parser.add_argument("--data", type=Path, default=Path("benchmark/wording-data/cache"))
    parser.add_argument("--out", type=Path, default=Path("prior/oov.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    pairs = {k: read_jsonl(args.data / f"{k}.jsonl") for k in MODES}
    original, familiar = pairs["original"], pairs["familiar"]
    if (original.keys() != familiar.keys()
            or any(t.get("split") != "val" or t["cases"] != familiar[k]["cases"]
                   or t["code"] != familiar[k]["code"] for k, t in original.items())):
        raise ValueError("use paired wording validation data only")
    report = {"n": len(original), "hashes": {k: fingerprint(args.data / f"{k}.jsonl") for k in pairs},
              "runs": {}}
    for model_name in ("clock", "rotary"):
        for seed in (17, 83):
            key = f"strong-{model_name}-{seed}"
            run = args.root / key
            if not run.exists():
                run = args.root / f"pilot-{model_name}-random-{seed}"
            model, vocab, meta = load(run / "last.pt")
            if meta["step"] != 1200:
                raise ValueError("expected step 1200")
            scores = {k: compare(model, vocab, ts, k) for k, ts in pairs.items()}
            report["runs"][key] = scores
            print(key, {k: [r["passed"] for r in v.values()] for k, v in scores.items()}, flush=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
