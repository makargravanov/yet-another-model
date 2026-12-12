# A longer-tailed second read and a source-clock intervention

**Result:** replacing only the second distance penalty did not solve
position sensitivity. Shifting the **coordinate**, without removing any
preamble words, restored most of the original score. The latter is a
post-hoc diagnostic with known preamble boundaries, not a practical decoder.

## Fixed comparison

See [the plan](TAIL_PLAN.md) and [ordinary stencil study](STENCIL.md).
Two final checkpoints per architecture, seeds 17 / 83, 532,966 parameters,
same tokenizer, eight numeral slots, no pretraining, 1,800 identical
training updates and 43,134 examples per model per seed. The new reader
uses a `log1p` penalty for the second lookup only. Random initialization is
bit-identical to ordinary stencil; tests check cached vs full decoding,
padding invariance, causal target updates, gradient propagation and exact
identity of logits if the old second penalty is restored.

The 768 non-repair rows are **the same validation set** as before.
Insert the 16 known lexical tokens of `Write the full function for the inputs.`
followed by two newlines. Repeat 1, 2 or 8 times. Hold numeral bindings
fixed to the clean prompt so differences do not come from remapping
numeric symbols. Complete-function greedy generation, cap 192, batch 48.
No filtering by correctness. The clean answers exactly reproduce the
corresponding 768 outputs of the original full 1,146-row runs.

| Condition | Ordinary /768 | Log-tail /768 |
|---|---:|---:|
| Unchanged | 480 / 458 | 475 / 475 |
| **+32 before, primary** | **0 / 0** | **0 / 0** |
| +16 before | 24 / 3 | 19 / 17 |
| +128 before | 0 / 0 | 0 / 0 |
| Same +32 after | 436 / 410 | 439 / 470 |

Even the clean result is mixed. Against ordinary stencil, the new reader
gained 0 / 22 and lost 5 / 5 cases. All its clean passes matched the
reference after stripping trailing whitespace. On familiar phrasing,
pipeline counts were 284 / 283 out of 288 and control flow 191 / 192 out
of 192. Neither reader solved a clean unfamiliar wording. The primary
failure was not just syntax: ordinary stencil still parsed on 655 / 436
perturbed rows, despite passing zero. None hit the decode cap there.

Training CPU: ordinary 183.13 / 185.45 s, log-tail 186.32 / 183.88 s.
Clean 768-prompt generation: ordinary 3.57 / 3.47 s for 40,332 / 43,010
tokens; log-tail 4.65 / 3.06 s for 43,939 / 43,956. Shorter failed outputs
can look faster. All timings, exact counts, syntax, per-ID paired changes,
per-suite scores, wording splits, generated lengths, cap counts and local
detail hashes: [seed 17](tail_validation_17.json), [seed 83](tail_validation_83.json).

## Post-hoc: move only the source coordinate

Keep the same frozen checkpoints. For the primary +32 preamble, measure
`gap = address[32] - address[0]` where index 0 is BOS. Mean gap is
25.47 / 28.28 ticks for ordinary stencil and 28.11 / 27.47 for log-tail.
No learned model or generation setting changes:

1. **Compensate:** subtract this per-prompt scalar from *all* addresses of
   the prefixed tape. Same keys, values, attention masks, pooled summary,
   token identities and ordering as in the failed +32 probe.
2. **Displace:** add this same scalar to the clean addresses. The decoder
   gets the clean words and context only. A second source pass measures
   the counterfactual displacement; both probes assert equal per-row gaps.

| Condition | Ordinary /768 | Log-tail /768 |
|---|---:|---:|
| Prefix + compensated addresses | 462 / 442 | 474 / 476 |
| Clean words + displaced addresses | 120 / 119 | 19 / 105 |

After compensation, ordinary stencil recovered 462 of its 480 clean
passes at seed 17 and 441 of 458 at seed 83, plus one new pass. Log-tail
recovered 473 / 475 of its 475 clean passes, with one new pass at each
seed. A clock shift alone can break many tasks, but did not replicate the
entire failure: visible words, attention competition or pooled context
may also matter. This does **not** show that any model understands arbitrary
long documents. See [seed 17](tail_address_17.json), [seed 83](tail_address_83.json).

### An actual failure and recovery

Ordinary stencil, seed 17, `synthesis/f1be30d84842d8d8`:

> Write solve(x) for an integer: reduce modulo 3, then subtract 13. Return the result.

The clean prompt and the prefixed prompt with corrected source coordinates
both produced:

```python
def solve(x):
    x = x % 3
    x = x - 13
    return x
```

Adding the 32-token preamble without correction produced valid Python, but
the first return is wrong and the next line is unreachable:

```python
def solve(x):
    return x + 13
    return x
```

For input 5 that gives 18 rather than −11. This is the shortest prompt
among those passing clean and compensated, failing after displacement
alone, and yielding parseable code with the prefix.

## Reproduce

From the experiment directory, prepare ordinary mixed runs as documented
in [STENCIL.md](STENCIL.md). Use a clean run directory. The isolated driver
restores the original factories on exit and never changes the shared CLI.

```bash
python -B -m unittest architecture.test_tail
for seed in 17 83; do
    a=architecture/runs
    b="$a/stencil-combined-$seed"
    out="$a/tail-combined-$seed"
    python architecture/tail.py train --model stencil --train combined/cache/train.jsonl \
        --val combined/cache/val.jsonl --steps 1800 --seed "$seed" --width 128 --batch 24 \
        --threads 1 --out "$out" --val-every 300 --snapshots 600 1200 --symbols 8
    python architecture/tail.py generate --checkpoint "$out/last.pt" \
        --input combined/cache/val.jsonl --output "$out/val.jsonl"
    python -m benchmark.evaluate combined/cache/val.jsonl "$out/val.jsonl" \
        --out "$out/val.score.json" --details "$out/val.details.jsonl"
    python architecture/tail_stress.py --seed "$seed" --baseline "$b" --candidate "$out" \
        --out "architecture/tail_validation_$seed.json"
    python architecture/tail_address.py --seed "$seed" --baseline "$b" --candidate "$out" \
        --out "architecture/tail_address_$seed.json"
done
```

Run the final two commands in sequence: the diagnostic validates checkpoint
and paired prediction hashes against the newly generated stress report.
This recipe writes new timing metadata to the named report paths.
Only aggregate reports, scripts and this example belong in source control.

