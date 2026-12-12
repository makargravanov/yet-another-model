# A visible signature as the origin of the source clock

This post-hoc check replaces the [known-length diagnostic](TAIL.md) with
an inference rule based only on what the prompt says. No retraining, reranking,
program grammar or task-specific code emission. **The rule assumes a single
public function signature and recognizably phrased instructions.** It is a
solution to one positioning problem, not an unrestricted code-generation model.

## Rule and fairness controls

1. Inspect *training inputs*, not reference programs. The name token in a
   unique “Write solve(…)” or “Implement solve(…)” declaration is always at
   index 3, counting BOS as zero. Median of 4,096 eligible pipeline inputs
   and 8,704 mixed inputs separately: 3 in both cases. In mixed training
   the 4,042 two-signature repairs are skipped.
2. At inference, find the unique declared name in the **whole visible
   input**. For a recognized declaration at position `j`, take
   `d = max(0, j - 3)`. Abstain on ambiguous names, repeated calls or
   unsupported syntax. Do not feed the perturbation category, length,
   expected outputs, IDs, challenge labels or unit tests to the model.
3. For stencil, subtract `address[d] - address[0]` from every source
   address. **No source text, keys, values or masks are removed.** For
   ordinary RoPE, shift the cross-attention source phase by rotating the
   cached keys by `−d` positions. For RoPE + clock, do **both**. The
   encoder self-attention, relative source phases, values, target caches
   and model weights do not change. All models get the same information.

Each model is compared against its own unchanged decoder on identical
prompt bytes with all eight numeric slots freshly bound from those bytes.
The preamble can therefore change slot identities compared with a clean prompt,
unlike the causal probe in TAIL.md. This prevents a hidden clean-input oracle.
The unchanged decoder must reproduce the saved clean predictions byte for byte.
Rows with no address adjustment must keep their exact decoded output.

[Study plan](ANCHOR_PLAN.md) and [rotary-control extension](ANCHOR_CONTROL_PLAN.md).
No held-out or external tasks. These are repeatedly examined **validation**
prompts and two training seeds, not independent samples of new task families.

## Conditions

The primary test puts 32 neutral lexical tokens **before** the prompt.
For each visible source, use a deterministic randomized sequence of eight-token
sentences drawn from “Write the result.”, “Return the result.”,
“Write and return.” and “Implement and return.”, each with two newlines.
The same input gets the same sentences regardless of model, seed or width.
Check +16 and +128 before, and the same 32 after the prompt or just after
the first instruction delimiter. A separate unfamiliar English preamble is
“Please provide a complete Python function.” The fixed +32 reuses the
wording in TAIL.md. None of the added text supplies answer information.

The mixed evaluation uses 768 validation tasks, excluding the duplicates
from full-specification repair. The first 384 are byte-identical to the
standalone pipeline tasks. Compare width-128 stencil and log-tail against
the RoPE and RoPE + clock controls at the same parameter budget
(532,966–533,398, internal Transformer width 88). Greedy full functions,
batch 48, 192-token cap, one CPU thread, bounded functional scoring.
Each entry shows **seeds 17 / 83**, not repeated evaluations of the same
weights. Unless specified, the table is for the anchored versions.

## Mixed validation results

| Condition | Stencil | Log-tail | RoPE | RoPE + clock |
|---|---:|---:|---:|---:|
| Unchanged, no intervention | 480 / 458 | 475 / 475 | 408 / 398 | 471 / 473 |
| Unchanged, anchored | 480 / 458 | 475 / 475 | 408 / 398 | 470 / 473 |
| **+32 before, no intervention** | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** |
| **+32 before, anchored** | **465 / 448** | **477 / 478** | **353 / 320** | **461 / 440** |
| +16 before | 480 / 458 | 477 / 477 | 375 / 363 | 468 / 459 |
| +128 before | 405 / 424 | 461 / 457 | 137 / 141 | 449 / 357 |
| +32 after | 457 / 414 | 453 / 453 | 288 / 237 | 444 / 448 |
| +32 mid-task | 0 / 0 | 2 / 1 | 0 / 1 | 0 / 1 |
| Unfamiliar preamble | 457 / 389 | 478 / 479 | 196 / 326 | 413 / 446 |
| Fixed +32 before | 463 / 444 | 475 / 480 | 329 / 359 | 462 / 467 |

Against the similarly anchored RoPE + clock, log-tail gained **16 and 41**
primary cases and lost **0 and 3** on the same IDs. At seed 17 one of
the gains asked for `x - y` if the sum was below 3; RoPE + clock returned
`3 - x`. At seed 83 a loss asked to reverse a list after filtering values
above 10: log-tail generated `x[::-10]` instead of `x[::-1]`.
The two extra wins over log-tail's own clean score at seed 17 do not
establish a benefit from distractors: the changed input also changes
the numerical-slot permutation.

The rule activates on 768/768 prefixed rows and 288/768 unmodified rows.
It cannot distinguish a redundant preamble from real instructions that
precede the signature. **All four models at both seeds** scored 96/96 on
the matched familiar phrasing, then 0/96 with the same words but the
signature sentence last, both with and without the anchor. Of the 288
unfamiliar-wording rows on the +32 primary, log-tail passed only 0 / 1.
The suffix and middle rows use the same token block at a different location.
The imperative wording is intentionally artificial, not guaranteed to be
inert to a reader. These results isolate sensitivity to placement, not a
general improvement in English comprehension.

**Primary batched generation CPU seconds** and tokens including EOS:

| Model | CPU s | Generated tokens | Exact /768 | Parsed /768 |
|---|---:|---:|---:|---:|
| Stencil | 3.38 / 3.99 | 39,512 / 38,946 | 465 / 448 | 613 / 490 |
| Log-tail | 4.75 / 3.96 | 43,212 / 43,248 | 477 / 478 | 656 / 673 |
| RoPE | 10.30 / 7.11 | 44,904 / 42,144 | 350 / 315 | 668 / 657 |
| RoPE + clock | 8.48 / 8.20 | 44,634 / 43,343 | 461 / 440 | 701 / 694 |

Timing includes tokenization, displacement estimation, generation and
detokenization but excludes offline train calibration, checkpoint loading
and task execution. A single measured pass on a shared CPU is not a GPU
throughput prediction. At the two seeds, log-tail hit the cap on 3 / 0
primary prompts, ordinary stencil on 0 / 1, neither control hit the cap.

## Smaller pipeline replay

Separate width-96 slotted stencil, 306,318 parameters. These are the same
384 synthesis tasks as in the mixed set, but a different training mix,
schedule, token vocabulary and model size. It is not a scaling comparison.

| Input | Original /384 | Anchored /384 |
|---|---:|---:|
| Clean | 283 / 283 | 283 / 283 |
| +32 before | 0 / 0 | 277 / 275 |
| +16 before | 82 / 18 | 280 / 281 |
| +128 before | 0 / 0 | 161 / 241 |
| +32 after | 264 / 251 | 264 / 251 |
| +32 mid-task | 7 / 0 | 7 / 0 |
| Unfamiliar preamble | 0 / 1 | 281 / 282 |

The wide seed difference at +128 and failure after the first instruction
show the limits of one global origin. The offset is not a relevance detector.

## One actual behavior change

Log-tail seed 17, `control_flow/24148d736054ad8c`:

> Write solve(x, y) for integers. If y is not divisible by 4, return the larger input. Otherwise return x plus 2.

For this prompt the random prefix is “Write and return.” followed by
“Implement and return.” three times, each sentence followed by two newlines.
Unanchored:

```python
def solve(x, y):
    if y % 2 == 0:
        return v * v
    return total
```

With the same words and inferred origin (also the clean answer):

```python
def solve(x, y):
    if y % 4 != 0:
        return max(x, y)
    else:
        return x + 2
```

For `(7, 4)` the former refers to undefined `v`, the latter returns 9.
Move the same prefix just after “for integers.” and even the anchored
version generates an invalid second `else`. This is an illustrative
example, not a random sample.

## Reproduce

From the experiment directory, generate the two benchmark suites, mixed
data, and frozen runs as in [STENCIL.md](STENCIL.md) and [TAIL.md](TAIL.md).
Use new output directories for new runs. The following commands rewrite
the local JSON reports with fresh timing and checkpoint hashes.

```bash
python -B -m unittest architecture.test_anchor
python -m benchmark.wording
a=architecture/runs
for seed in 17 83; do
    python architecture/anchor_eval.py --seed "$seed" --pilot "$a/symbols-stencil-$seed" \
      --mixed "$a/stencil-combined-$seed" --tail "$a/tail-combined-$seed" \
      --out "architecture/anchor_validation_$seed.json"
    baseline="$a/rotary-combined-$seed"
    if [[ $seed = 17 ]]; then baseline=combined/runs/symbols-rotary-w128-17; fi
    python architecture/anchor_rotary.py --seed "$seed" --rotary "$baseline" \
      --rclock "$a/rclock-combined-$seed" --out "architecture/anchor_control_$seed.json"
done
python architecture/anchor_compare.py
```

The comparison script checks hashes of the local verdicts, the data split,
prompt token counts, inferred offsets and IDs, verifies equal prompt texts
across widths and reports shortest opposite disagreements. The JSON files
contain aggregate checks, not model weights or full prediction traces.

- [Stencil 17](anchor_validation_17.json), [stencil 83](anchor_validation_83.json).
- [RoPE controls 17](anchor_control_17.json), [RoPE controls 83](anchor_control_83.json).
- [Paired changes and examples](anchor_comparison.json).

