# Dual with a recurrent Transformer controller

This ablation replaces only Dual's first decoder GRU. The bidirectional
prompt GRUs, the second decoder GRU, the address clock, both source reads,
and the output head are untouched. A causal Transformer block is reused
twice per 16-token chunk. One memory token initialized from the original
source summary carries state between chunks. For streaming inference the
current partial chunk is replayed, so weight sharing need not save CPU.
The feed-forward width is adjusted to match the original parameter count.

This is chunk recurrence, inspired by [Recurrent Memory Transformer](https://arxiv.org/abs/2207.06881),
plus weight tying across depth, as in [Universal Transformers](https://arxiv.org/abs/1807.03819).
It does not reproduce either published architecture exactly.

## Pilot protocol

Train Dual, Dual-recursive, Stencil, and RoPE with the existing mixed English
corpus, a common vocabulary, and a 600-update budget per seed (17, 83).
Measure one greedy answer with bounded functional evaluation on existing
development sets, not on the previously opened closed test. Report CPU
training time and CPU decoding time separately; no inference-time reranking.
Streaming/full-sequence equivalence and absence of target lookahead are
covered by unit tests.

After preparing the previous sprint's English mixture, run for each model
and seed:

```bash
PYTHON_BIN=python bash recursive_controller/run.sh dual-recursive 17
python -m unittest -q architecture.test_recursive_controller
```

The previous experiment's exact-resume files are intentionally not migrated;
use its pinned source revision to resume those historical runs.

## Results (seed 17 / 83)

| Model | English-to-Python dev (/128) | MBPP dev (/16) | Synthetic dev (/1146) | Train CPU seconds |
|---|---:|---:|---:|---:|
| Dual GRU | 15 / 13 | 0 / 0 | 568 / 550 | 144.1 / 143.6 |
| Dual recursive controller | 14 / 5 | 0 / 0 | 496 / 537 | 165.2 / 164.4 |
| Stencil | 8 / 8 | 0 / 0 | 587 / 533 | 97.8 / 98.5 |
| RoPE | 10 / 3 | 0 / 1 | 5 / 1 | 144.5 / 137.6 |

Dual and its replacement have 604,042 and 604,040 parameters, respectively.
The change did not improve pass@1 in this pilot. On one CPU thread, for
64 output tokens with a 64-token input, median decode alone took 67.4 ms
versus 33.3 ms for the GRU. With 512 input tokens it took 71.5 versus 38.1 ms.
The implementation replays the partial chunk; these results do not rule
out caching inside the recurrent block or using another recurrence schedule.
[Metrics](validation.json) · [Equal-work runtime](timing.json).

A separate [v16 writer study](V16.md) isolates the much smaller input GRU
of the upstream character-level workspace model; it is not the same task.
