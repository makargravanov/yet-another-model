# Can a learned content-only fallback skip a gap?

[Fixed synthetic check](GATE_PLAN.md), not a new held-out result. The
[signature anchor](ANCHOR.md) dealt only with text before the declaration.
To test displacement **inside** a prompt, this arm leaves both source
and target clocks unchanged, uses no inferred anchor and changes only
the second read.

For each decoder token, compute the same attention scores as the
ordinary [stencil](STENCIL.md), then:

```text
local   = softmax(masked_scores - distance_penalty)
content = softmax(masked_scores)
g       = sigmoid(w @ hidden + b)
read    = ((1 - g) * local + g * content) @ values
```

The two distributions share keys, scores and values. The first read
is unchanged. There is one extra softmax, interpolation and scalar
projection, but only one second-read product with the value matrix.
Zero initial gate weights give an exact 50/50 mixture; ordinary parameters
start bit-identically. The gate adds 97 parameters (306,415 vs 306,318)
and no persistent generation cache.

Both seeds (17 / 83) use the same **4,096** training rows, **28,744**
sampled examples, 1,498,458 / 1,498,318 target tokens, 1,200 updates and
eight numeric slots. No pretraining, prompt jitter, syntax constraints,
anchor correction or test selection. Score the final greedy functions
with the same guarded evaluator, batch 48, cap 192 and fresh slot
bindings from the actual visible text. The 384 validation examples
include 96 unfamiliar-wording cases. Controls must exactly replay their
existing clean outputs.

## Result: no promotion

The gate needed at least 20 additional mid-task passes on *both* seeds,
with no more than ten lost clean passes. It added **−7 / 0** mid-task passes
and zero net clean passes. It was not selected for larger-scale training.

| Model | Parameters | Clean /384 | Middle +32 /384 | Prefix +32 /384 | Train CPU s |
|---|---:|---:|---:|---:|---:|
| Stencil | 306,318 | 283 / 283 | 7 / 0 | 0 / 0 | 64.19 / 62.35 |
| Gated stencil | 306,415 | 283 / 283 | 0 / 0 | 0 / 0 | 70.09 / 68.04 |
| RoPE | 306,084 | 247 / 251 | 0 / 8 | 1 / 19 | 93.79 / 92.66 |
| RoPE + clock | 306,342 | 284 / 272 | 5 / 7 | 13 / 0 | 97.96 / 94.95 |

All four had **zero exact** middle answers even where a few outputs passed
the supplied cases. Gated clean passes were exact, but not identical to
the ordinary stencil's set: 1 / 3 gains and 1 / 3 losses. Gated stencil
solved 0/96 unfamiliar-wording cases, 96/96 for familiar paraphrases of
those same tasks and 0/96 after moving the signature to the end at both
seeds. The middle insertion is the same randomized known-token block used
by the anchor probe, placed after the first instruction delimiter.

Fresh greedy generation took 3.19 / 1.97 CPU seconds on the 384 clean
prompts (25,724 / 28,107 emitted tokens) and 1.56 / 0.87 on the middle
stress (10,635 / 11,208 tokens). The faster failed responses were short,
not efficient solutions. CPU timings here are single-thread observations
on a shared machine, not a throughput guarantee.

## What the gate did

Mean weight of the distance-free distribution over generated tokens:

| Condition | Seed 17 | Seed 83 | Forced aligned /384 | Forced content /384 |
|---|---:|---:|---:|---:|
| Clean | 5.56% | 21.23% | 283 / 281 | 146 / 271 |
| Middle +32 | 7.00% | 20.81% | 0 / 0 | 3 / 0 |

The gate statistics came from separate free-generation replays with
identical outputs and one observation per active token. On the middle
condition, just 0 of 10,635 and 4 of 11,208 active steps gave the
distance-free distribution over 90% weight. The model was never trained
on injected gaps. The gate did not learn to switch strongly when confronted
with one. Even overriding it entirely failed to rescue the task. This
does not rule out a different training distribution or an independently
trained global reader.

**Example, seed 17** (`3ba8fdd73de7b3b8`):

> Write solve(x) for an integer: cap it at 9, then flip the sign. Return it.

Clean:

```python
def solve(x):
    x = min(x, 9)
    x = -x
    return x
```

With “Write the result. Implement and return. Write the result. Write and
return.” (two line breaks after each sentence) inserted after the colon:

```python
def solve(x):
    x = x - 9
    return x
```

For input 5 this gives −4 rather than −5. The program parses but neither
requested operation survived.

## Reproduce

From the experiment directory, generate the original pipeline data and
wording controls. Prepare the slotted controls under
`architecture/runs/symbols-{stencil,rotary,rclock}-{17,83}` using
`architecture/run_pair.sh` (see [STENCIL.md](STENCIL.md)).
The probe verifies clean predictions, split fingerprints, tokens, model
settings and equal sampled example and target-token counts.

```bash
python -B -m unittest architecture.test_stencil_gate
for seed in 17 83; do
    out="architecture/runs/symbols-stencil_gate-$seed"
    python architecture/stencil_gate.py train --model stencil --train benchmark/data/train.jsonl \
      --val benchmark/data/val.jsonl --seed "$seed" --steps 1200 --width 96 --batch 24 \
      --out "$out" --symbols 8 --val-every 200 --threads 1 --snapshots 200 400 800
    python architecture/stencil_gate_probe.py --seed "$seed" --out "architecture/stencil_gate_validation_$seed.json"
done
```

Raw counts, exact and syntax scores, forced-gate diagnostics, timings and
hashes: [seed 17](stencil_gate_validation_17.json), [seed 83](stencil_gate_validation_83.json).
Generated programs, per-ID verdicts and model weights stay in the local
ignored run directory.

