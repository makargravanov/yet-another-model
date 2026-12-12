# Stencil: reduced training and decoding cost, uneven control flow

Stencil replaces recurrent vector updates or target self-attention with
small fixed local neighborhoods. It keeps two dense reads of the encoded
source and a learned monotone address, so it is not linear-time dense
attention for the entire input/output pair. Model sources:
[stencil.py](../architecture/stencil.py).

Both fixed seeds were evaluated under the existing Stage B greedy protocol,
after the new checkpoint hashes were frozen in [the extension manifest](frozen-stencil-extension.json).
The extension does not alter any earlier result. Source/default-tokenization
parity and exact tensor replay are documented
[in the replay record](../architecture/stencil_replay.json).

| Model | Mixed test /1137, seed 17 / 83 | Without full-spec repair /768 | Train CPU s (same updates) |
|---|---:|---:|---:|
| Stencil (532,966 parameters) | 738 / 706 | 478 / 459 | 183.13 / 185.45 |
| Dual clock + cursor (533,642) | 745 / 746 | 474 / 476 | 270.81 / 283.71 |
| RoPE + clock | 707 / 703 | 464 / 467 | 294.18 / 308.98 |
| Plain RoPE | 632 / 618 | 410 / 403 | 286.98 / 300.80 |

Numbers in columns are per seed, not counts combined across test sets.
Stencil is about 1.6–1.7× faster to train than RoPE+clock to the same
update count on this single CPU environment, not universally more accurate.
On the 768 primary nonrepair tasks, it wins one seed and loses the second
against RoPE+clock. Seed 83 loses 20/64 filtered-sum tasks; both solve all
find and piecewise tasks. Worded prompts outside the learned lexicon remain
unsolved. Both stencil seeds score **0/37** on the HumanEval-derived literal
slice and **0/24** on independently specified utilities. Neither is an
official HumanEval estimate.

Nearby matched-CPU snapshots on validation and batch-one plus real batched
generation measurements are in [the comparison](../architecture/stencil_comparison.json)
and [latency table](../architecture/stencil_mixed_timing.json). One illustrative
fixed-length case (64-token prompt, 128 generated tokens, batch 1, one
thread) is 0.80 + 55.00 ms for Stencil vs 1.58 + 73.35 ms for RoPE+clock,
encode plus decode. Do not equate this CPU benchmark with GPU throughput.
See [compact held-out outcomes](stencil-extension-holdout/summary.json).
