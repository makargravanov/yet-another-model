# Do training lengths make a better clock initializer?

**A predictable start helped more than fitting a corpus-wide length ratio.**
Random rate projections failed almost completely on seed 17 but not 83.
Both constant starts avoided that final collapse. The fitted ratio lost
six prompts to a simple unit-rate start in one seed and gained fourteen
in the other. The difference averages +0.35 percentage points over the
two runs, or +0.26 points after excluding repairs. Two seeds do not
establish that the ratio is better. I would keep the simpler unit start
as a control.

## Validation

Greedy passes **out of 1,146**, reported as **seed 17 / 83**. Every final
pass matched the reference after trimming trailing whitespace. All six
final runs failed all 384 unfamiliar-wording prompts.

| Start | Step 600 | Step 1,200 | Step 1,800 | Final non-repair /768 | Train CPU s |
|---|---:|---:|---:|---:|---:|
| Random | 0 / 691 | 0 / 683 | 1 / 694 | 0 / 417 | 271.32 / 268.25 |
| Unit | 696 / 44 | 707 / 692 | 702 / 688 | 420 / 414 | 272.94 / 269.15 |
| Balanced | 640 / 678 | 704 / 703 | 696 / 702 | 417 / 421 | 274.19 / 264.79 |

Balanced also spent 2.60 / 2.40 CPU seconds fitting lengths. It avoided
an early failure in both seeds, but only two trials are available. At step
600, eight of Unit's 44 passes and one of Balanced's 678 passes in seed 83
were case-only, not exact matches.

Teacher forcing hid the seed-17 failure. Random had the **lowest** final
validation token loss (0.329 vs 0.445 Unit and 0.371 Balanced), despite
generating only one correct answer. Post-hoc, teacher-forced mean terminal
decoder/source address ratios were 0.250 / 0.577 for Random, 0.587 / 0.588
for Unit and 0.604 / 0.575 for Balanced. The failed run drifted farthest;
these observations alone do not establish causality. No reference tokens
or endpoints were available to greedy decoding.

### What differed?

Seed 83, task `synthesis/eaa674405c3a74c7`:

> Implement solve(x) on a list of integers. Keep the first 4 items. Then take absolute values. Then reverse the list. Then drop the first 2 items. Return it.

Balanced and Random generated:

```python
def solve(x):
    x = x[:4]
    x = [abs(v) for v in x]
    x = x[::-1]
    x = x[2:]
    return x
```

Unit used `x[::-2]` instead of `x[::-1]`, confusing the stride with the
next instruction's count. The reverse happened in seed 17 on
`synthesis/cb1ebbae9ba4cba2`: Unit reproduced all six steps, while Balanced
silently omitted `x = x + 5` between negation and subtraction.

[Per-checkpoint and paired scores](validation.json) ·
[Teacher-forced diagnostics](endpoints.json)

## Protocol

This is an initialization ablation for the ordinary wide-range recurrent
`clock`, not a new model. Each source and decoder step gets a positive
increment `0.03 + 1.94 * sigmoid(logit)`. The model uses the distance
between cumulative positions to bias its attention over the prompt. The
decoder never sees how long a correct solution should be.

Three start conditions:

- **Random**: the trainer's default, including both rate projections.
- **Unit**: zero the final weight and bias of each rate projection. Every
  source and decoder increment starts at one, independent of token content.
  These parameters are still trained. This is not a permanent diagonal or
  the narrower-range `paced` variant.
- **Balanced**: exactly the same weights as Unit except for two opposite
  bias scalars. Fit a single length ratio using only training examples after
  tokenization. No per-suite labels, validation lengths or hand-built rules.

There are `S = 1,100,325` unpadded source ticks (BOS + prompt + EOS) and
`T = 661,072` decoder ticks (predict code + EOS) in training. Choose
`r_source = 2T/(S+T) ≈ 0.750622` and `r_target = 2S/(S+T) ≈ 1.249378`.
Their mean is one, and `S*r_source = T*r_target`. Invert the sigmoid mapping:
the source bias is −0.525981, the decoder bias +0.525981. This equalizes
**mean** terminal positions at initialization (64.799), not the endpoints
of individual programs. The training ratio S/T differs by suite: about
1.08 for synthesis, 1.26 for control flow and 2.71 for repair.

Same 532,610 parameters (width 128), 474-token train-only vocabulary,
eight prompt-bound numeral slots, no pretraining, no auxiliary address
loss. Same 12,746 training examples, optimizer and update sequence within
each seed: 1,800 AdamW updates, batch size up to 24, 43,134 examples total.
Seed 17 was the pilot. Seed 83 replicated all three arms. Compare the
last checkpoint; earlier scores are from that same schedule. The sealed
test split was not accessed by this study.

Greedy decoding gets the prompt only (max 192 new tokens). The bounded
evaluator compares outputs on cases and reports exact code matches after
trimming trailing whitespace. These are synthetic development prompts.
Of 1,146 rows, 378 repair prompts repeat full synthesis specifications and
test cases with added faulty code; the 768-row non-repair score removes
that duplication. The two seeds share the same validation prompts.

CPU times count the one-thread update loop, not validation, generation,
checkpoint I/O or startup. Balanced additionally pays for re-fitting the
same tokenizer and counting lengths in this isolated wrapper. The metrics
file records that cost separately so it is not hidden in the comparison.

## Reproduce

From the lab root with dependencies installed and the train/validation
inputs for all three suites available:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m combined.prepare
python -m unittest -v prior.clock_init.test_experiment
for mode in random unit balanced; do
    python -m prior.clock_init.experiment "$mode" 17
done
python -m prior.clock_init.score --seeds 17 --steps 1800 --out prior/runs/clock_init/pilot.json
for mode in random unit balanced; do
    python -m prior.clock_init.experiment "$mode" 83
done
python -m prior.clock_init.score
python -m architecture.coordinates --val combined/cache/val.jsonl \
    --out prior/clock_init/endpoints.json \
    prior/runs/clock_init/random-17 prior/runs/clock_init/unit-17 prior/runs/clock_init/balanced-17 \
    prior/runs/clock_init/random-83 prior/runs/clock_init/unit-83 prior/runs/clock_init/balanced-83
```

The recorded random-17 baseline reused `combined/runs/symbols-clock-w128-17`
instead of duplicating that training run. The scorer falls back to this
directory if `prior/runs/clock_init/random-17` is absent; the endpoints CLI
needs the actual run directory. Each training command uses an isolated
constructor wrapper; generation and endpoint diagnostics are unchanged.
Checkpoints and per-task generations are local outputs only.
