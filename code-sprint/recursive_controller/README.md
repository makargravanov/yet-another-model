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
