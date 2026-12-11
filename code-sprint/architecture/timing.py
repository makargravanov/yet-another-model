"""Fixed token-count CPU probe; no corpus or generated-code scoring."""
import argparse
import json
from pathlib import Path
import platform
import statistics
import sys
import time

import torch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.models import build, parameter_count
from reports.speed import state_bytes


@torch.inference_mode()
def measure(model, prompt, continuation):
    wall, cpu = time.perf_counter_ns(), time.process_time_ns()
    memory = model.encode(prompt)
    enc_cpu = time.process_time_ns()
    enc_wall = time.perf_counter_ns()
    cache = None
    for token in continuation:
        _, cache = model.decode(memory, token, cache)
    end_cpu = time.process_time_ns()
    end_wall = time.perf_counter_ns()
    return dict(encode_ms=(enc_cpu - cpu) / 1e6, decode_ms=(end_cpu - enc_cpu) / 1e6,
                encode_wall_ms=(enc_wall - wall) / 1e6, decode_wall_ms=(end_wall - enc_wall) / 1e6,
                encoded_bytes=state_bytes(memory), cache_bytes=state_bytes(cache))


def benchmark(kinds, prompt_lengths, completion_lengths, width, vocab, repeats):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    models = {k: build(k, vocab, width).eval() for k in kinds}
    generator = torch.Generator().manual_seed(7)
    rows = []
    for length in prompt_lengths:
        prompt = torch.randint(3, vocab, (1, length), generator=generator)
        for out in completion_lengths:
            continuation = torch.randint(3, vocab, (1, out), generator=generator).split(1, dim=1)
            for model in models.values():
                measure(model, prompt, continuation)
            trials = {kind: [] for kind in kinds}
            for repeat in range(repeats):
                start = repeat % len(kinds)
                for kind in kinds[start:] + kinds[:start]:
                    trials[kind].append(measure(models[kind], prompt, continuation))
            for kind, samples in trials.items():
                medians = {k: round(statistics.median(s[k] for s in samples), 4) for k in samples[0]}
                rows.append(dict(kind=kind, params=parameter_count(models[kind]), prompt=length,
                                 steps=out, **medians))
    return dict(torch=str(torch.__version__), threads=1, batch=1, platform=platform.machine(),
                vocab=vocab, width=width, medians_over=repeats, rows=rows,
                protocol="Fixed random IDs identical for all models, no sampling or EOS, no scoring.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["clock", "rotary", "rclock", "dual"])
    parser.add_argument("--prompts", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--outputs", type=int, nargs="+", default=[32, 128])
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--vocab", type=int, default=405)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("timing.json"))
    args = parser.parse_args()
    report = benchmark(args.models, args.prompts, args.outputs, args.width, args.vocab, args.repeats)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{len(report['rows'])} timings measured")


if __name__ == "__main__":
    main()
