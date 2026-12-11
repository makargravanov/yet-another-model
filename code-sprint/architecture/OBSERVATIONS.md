# Validation notes: is the clock useful?

**Scope.** These are running development measurements, **not** final held-out
test results. The 384 synthetic pipeline prompts are the same in each run,
96 each for new compositions, greater depth, new literals and unseen
wording. The two seeds are repetitions, not 768 independent tasks. Models
must emit the entire function. Success means all bounded behavioral probes
pass; exact reference matches are tracked separately in `validation.json`.

## Ordered transformations

Each run gets 1,200 updates, a nominal batch of 24 and 28,744 training
examples. The target budgets are identical within seed (1,498,458/1,498,318
tokens at seeds 17/83). These variants use ordinary lexical tokens and
digit decomposition, no numeral slots or extra training corpus.

| Architecture | Passed 17 / 83 | Depth 17 / 83 | Training CPU seconds 17 / 83 |
|---|---:|---:|---:|
| RoPE Transformer, 305,572 weights | 148 / 136 | 52 / 41 | 94.2 / 96.8 |
| Recurrent, two unconstrained reads | 136 / 112 | 33 / 15 | 110.2 / 110.1 |
| Recurrent + learned clock, 305,282 weights | 188 / 190 | 92 / 93 | 107.8 / 111.9 |
| RoPE + bounded cross-attention clock | 185 / 184 | 89 / 87 | 99.5 / 98.3 |

The **depth gain mostly transfers to the Transformer**. This points to
the address bias, not evidence that a recurrent backbone generally beats a
Transformer. With seed 17, unit-rate diagonal bias instead of learned
coordinates got 68/96 on depth; the bounded recurrent clock got 93/96.
At the same 1,200 updates the recurrent clock costs more training CPU
time. Under the lower shared CPU cap, the last affordable recurrent
snapshot was step 1,000 in each seed: 188 and 190 passes at 89.65 and
93.34 CPU seconds, versus RoPE's 148 and 136 at 94.19 and 96.80.
These are discrete checkpoints, not identical times or LR fractions.

Unslotted recurrent clock seed 17 is exact on all 96 new compositions
and 92 of 96 longer chains. All 96 unseen English wording variants are
**syntactically invalid**. Both seeds solve **zero** unseen-wording tasks.
Consequently 188/384 should not be read as general English comprehension.

### Concrete validation example, seed 17

`a6ebf1f4a2be6092`: *Implement solve(x) on an integer. Subtract 4. Then reduce
modulo 9. Then decrease it by 8. Then take the absolute value. Then scale
it by 7. Then flip the sign. Return it.*

Recurrent clock, raw greedy output:

```python
def solve(x):
    x = x - 4
    x = x % 9
    x = x - 8
    x = abs(x)
    x = x * 7
    x = -x
    return x
```

RoPE control, raw greedy output:

```python
def solve(x):
    x = x - 4
    x = x % 9
    x = x - 8
    x = abs(x)
    x = -x
    x = - - x
    return x
```

On input `4` the expected answer is `-56`; the control missed the scaling
step and would return `-8`.

## Reversible numeral slots for *both* models

The numeral is bound from the prompt only. A generated slot restores the
exact original digits; this explicitly tests **copying**, not arithmetic
understanding. Numeric magnitudes are hidden when slots are used.

| Architecture | Passed 17 / 83 | Depth 17 / 83 | New literals 17 / 83 | Wording 17 / 83 |
|---|---:|---:|---:|---:|
| RoPE, 306,084 weights | 247 / 251 | 57 / 59 | 95 / 96 | 0 / 0 |
| Recurrent clock, 306,050 weights | 276 / 284 | 84 / 92 | 96 / 96 | 0 / 0 |

At step 1,000 under the lower training CPU budget, the slotted clock got
276 / 285 in 89.96 / 90.49 s vs 247 / 251 in 93.79 / 92.66 s for full
RoPE. The 1,200-step paired discordances were 32 clock-only vs three
RoPE-only successes at seed 17, and 34 vs one at seed 83. For instance,
on `06af8d75d60b4c38` (an integer task) both seed-17 models correctly
reach `x = 5 - x`. The recurrent model then emits
`x = [abs(v) for v in x]`, iterating over an integer; RoPE correctly
uses `x = abs(x)`. The examples are illustrative, not extra probes.

## Pretraining is not a uniform gain

Seed 17, no symbols, matched 1,024-token vocabulary fitted on training
plus the same balanced English/Python corpus, 1,200 task updates.
Adding 320 prefix-continuation updates **in addition** to this budget:

| Model | Before → after, passed /384 |
|---|---:|
| Original cursor memory | 106 → 135 |
| Additive sinusoidal Transformer | 40 → 55 |
| Learned recurrent clock | 190 → 120 |
| RoPE Transformer | 154 → 151 |

The strongest recurrent setup lost depth successes (94 → 18) despite
gaining five unseen-wording successes. This is one seed and extra CPU
time, not an equal-compute claim or a conclusion about pretraining in
general. See `README.md` for the precise objective and reproducibility.

## Prompt order is a separate failure

With the original unslotted training split and seed 17, changing only
signature sentence position in 96 matched validation prompts dropped
the recurrent clock from 96/96 to 0/96 and RoPE from 96/96 to 1/96.
Training with `--move-header 0.5` raised the moved-order scores to 96/96
and 95/96 respectively. **That transformation was exposed in training.**
No original held-out-wording task passed in either augmented run. This
intervention addresses placement sensitivity, not new vocabulary or broad
task comprehension.

For the matched diagnostic, generate the validation prompt files with
`python -m benchmark.wording`, then run
`python architecture/wording.py RUN_A RUN_B` on unslotted models.
Each run writes a `wording.json` report; the variants share the same IDs.
