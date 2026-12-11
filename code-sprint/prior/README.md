# Warm starts and scalar transfer on English → Python

**A lexical prior helped the Transformers more than the recurrent models.**
Training on a few longer numbers improved numeral transfer, but the original
cursor model benefited much more than the otherwise stronger learned-clock
model. Neither intervention fixed novel English phrasing.

## Greedy validation results

Each cell shows passes out of 384 **(exact matches)** for seeds **17 / 83**
after 1,200 updates. Each column changes one thing: the three-digit arm uses
random initialization, not the lexical prior. No test results are reported.

| Model | Random | Shuffled | Lexical | Three-digit training |
|---|---:|---:|---:|---:|
| Cursor | 119 (118) / 133 (132) | 112 (110) / 113 (113) | 128 (127) / 133 (133) | 162 (162) / 228 (228) |
| Sinusoidal Transformer | 52 (52) / 9 (9) | 58 (56) / 30 (29) | 76 (76) / 67 (67) | 50 (46) / 47 (43) |
| Learned clock | 188 (188) / 190 (189) | n/a | 191 (190) / 190 (190) | 195 (195) / 205 (205) |
| Rotary Transformer | 148 (147) / 136 (135) | n/a | 158 (157) / 156 (156) | 147 (147) / 162 (161) |

Raw per-run metrics: [pilot initialization](validation.json),
[strong initialization](strong.json), [pilot scalar training](scalars.json),
[strong scalar training](strong-scalars.json), [prefix diagnostic](oov.json).

### Initialization: what changed?

On the pilot pair the lexical prior helps the sinusoidal Transformer much
more than the recurrent model. Most of the Transformer gain comes from
held-out operation combinations (50/9 → 74/67 out of 96); the memory model
was already at 96/96 for both seeds. On depth, memory goes from 21/36 to
29/37. Neither model solves unfamiliar wording or two-digit constants
reliably after this initialization (at most 2/96 per run per challenge).

A concrete seed-17 Transformer example (`3ba8fdd73de7b3b8`): “Write solve(x)
for an integer: cap it at 9, then flip the sign. Return it.” Random init
produces `x = -x` before `x = min(x, 9)`; lexical init gets the order right.
It also loses one previously correct task in each seed. The memory model
has 14 wins / 5 losses vs random in seed 17 and 13 wins / 13 losses in seed 83.

At the latest recorded snapshots under a **post hoc** 91 CPU-second training
cap including initializer overhead, lexical memory has 134/111 passes after
800 updates (80.42/76.67 s), versus 76/67 for lexical sinusoidal Transformer
after 1,200 updates (90.32/87.18 s). This compares recorded points below a
common ceiling, not identical elapsed times or compute-optimal schedules.

The stronger pair matters more: average pass rate moves from 49.22% to
49.61% on learned clock and from 36.98% to 40.89% on RoPE. The latter
improvement is mostly longer operation chains (52/41 → 62/60 out of 96).
At 800 updates the initialized RoPE model already passes 154/149 in
59.97/59.95 CPU s, against 148/136 in 94.19/96.80 CPU s for the plain
1,200-update control. At 800 the initialized clock passes 189/190 in
69.69/70.29 CPU s. These include the one-time prior fit (under 0.3 CPU s);
this does not mean that initialization itself speeds up optimizer steps.
Both stronger models still have zero *exact* solutions on the wording and
literal groups, regardless of initialization.

### Three-digit training: what changed?

In the pilot, cursor memory goes from 32.81% to 50.78% overall. On the 96
two-digit prompts, **exact** solutions move from 0/0 to 36/84. That includes
30/69 exact solutions on the 76 prompts without a zero: this cannot all be
explained by seeing zero for the first time. The sinusoidal Transformer gets
two finite-case passes in seed 17 but still zero exact two-digit solutions
in both seeds.

Task `b9ae1f0322b13dac`, with no zero:

> Write solve(x) for a list of integers: keep items greater than 13, then reverse the list. Return it.

The original seed-17 cursor model used `v > 3`. Both runs on augmented data
generated the exact reference:

```python
def solve(x):
    x = [v for v in x if v > 13]
    x = x[::-1]
    return x
```

A caution about finite cases: on task `08007cbd0c57c8a4` the augmented
sinusoidal Transformer used a threshold of 9 rather than 10. All provided
cases passed. The single-element input `[10]` would distinguish them.

On the stronger pair, three-digit training moves the clock from 49.22% to
52.08% and RoPE from 36.98% to 40.23% on all tasks. Yet the clock gets just
3/14 exact two-digit solutions and RoPE 0/1. The clock's advantage is
primarily depth, at 96/95 passes vs the cursor's 29/47. At step 800 the clock
already passes 194/195 (70.40/70.24 CPU s) vs RoPE's 147/162 at step 1,200
(93.21/91.28 CPU s). The offline data transformation takes about 0.5 CPU s.
Across both pairs, target tokens increase by 0.96%: 1,498,458 → 1,512,823
(seed 17) and 1,498,318 → 1,512,674 (seed 83).

Across 28 final checkpoints, 22 individual passes differ from the reference
text. As a secondary check, `prior.manifest` tries integers `n = -20..20`,
or lists `[n]` and `[n-1, n, n+1]`, on those non-exact passes. It catches
the threshold error above. The original scores are unchanged; surviving a
finite check does not prove equivalence.

## Protocol

These are validation diagnostics on the synthetic English → Python benchmark,
not test results, open-ended coding benchmarks or evidence from a larger model.
The inputs to greedy decoding are only an ID and an English prompt. A pass
requires every case for that task to match in the bounded interpreter. No
candidate is run as native Python; there is no reranking or repair.

The pilot pair is cursor memory vs a parameter-matched sinusoidal Transformer
(305,478 vs 305,572 weights); the stronger pair is learned-clock memory vs a
rotary Transformer (305,282 vs 305,572). No external corpus or symbol slots;
one shared 405-token vocabulary, batch 24, 1,200 AdamW updates, seeds 17/83.
Snapshots at 400, 800 and 1,200 updates (also 200 for pilots) share a single
1,200-step schedule. No best-checkpoint selection. We reused the architecture
pilots for the two seed-17 random controls, and four strong control runs.
Replaying the first 50 updates reproduced the logged mean training loss for
all eight random controls exactly. A separate 1,000-update integration check
used a different learning-rate schedule and is excluded. No validation or
test rows enter the fit.

- `train_cpu_s` is cumulative one-thread process CPU for training batches,
  including batch assembly, not validation, checkpoint I/O or startup.
  `init.cpu_seconds` is the extra one-off lexical fit. `gen_cpu_s` and
  `check_cpu_s` time greedy decoding and the interpreter separately.
  Timing is noisy on a shared CPU; these are step-matched measurements,
  not a simultaneous equal-time race.
- Each challenge has 96 tasks, 384 total. The same 384 tasks are reused for
  both seeds: they are *not* 768 independent problems. Exact match ignores
  trailing whitespace. Raw JSON reports contain counts rather than rounded
  percentages.

### A. Association-based initialization

Build two binary occurrence matrices over training prompt/body pairs. Center
and normalize columns. Ridge regression (diagonal penalty 0.1) discounts
correlations already explained by other prompt words. Keep only positive
associations with both marginal correlation and ridge coefficient over 0.20
on this corpus; require at least five occurrences and five absences.

Rotate prompt-only word vectors toward a weighted direction of associated
code tokens, preserving each original norm and a component of the original
direction. Weaker evidence yields a smaller angle. Code tokens, digits, rare
words and all other rows are untouched. No new parameters or generation-time
rules. On these 4,096 rows this shifts 48 of 405 embeddings via 56 links to
17 targets. It finds `add → +`, `divide → //` and `larger → max` without a
dictionary, but also spurious links such as `and → ,`.

The shuffled control rotates the same source vectors by the same angles but
permutes destination IDs with one fixed cycle. It preserves grouping (e.g.
words associated with the same operator still point in a common direction),
so it tests the **destination semantics**, not whether clustering itself helps.

### B. Alternate-support numeral training

Change a unique positive scalar in both prompt and body on 1,024 out of
4,096 rows (618 integer, 406 list, augmentation seed 9087). Skip indices,
slices, signed and ambiguous literals. Retain the original program structure.
New values have three digits, 200–899, with no 1 in the tens place. There
are no two-digit training literals. Original cases are not carried over.

All 1,024 edited programs matched the same single change in prompt and body.
The bounded interpreter completed the 24,842 original inputs without error;
this is a validity check, not a proof of semantic correctness. The reference
trainer sees **only** prompts and bodies, never their expected results.

Freeze the original vocabulary with `--vocab-train`. Longer training sequences
alter token counts and length-bucketing order; compare equal steps and show
the extra token cost. This is transfer between numeral lengths, not zero-shot
generalization from single digits. It also exposes a previously untrained
zero digit in byte fallback, another difference from the original support.

### C. Prefix sensitivity without changing prompt text

Use the stronger, unslotted final checkpoints on the [matched wording
probe](../benchmark/WORDING.md). Every familiar version starts with
`Implement`. Only the representation of that word changes; the other 51.77
input IDs on average remain untouched. `force_bytes` decodes to the exact
same text as the original input, verified by a round trip. The one-byte and
repeated-ID probes are intentionally lossy controls.

| First word representation | Clock 17 / 83 | RoPE 17 / 83 |
|---|---:|---:|
| Original lexical ID | 96 / 96 | 96 / 96 |
| One first byte (`I`) | 96 / 96 | 96 / 96 |
| Full UTF-8 bytes (9 IDs) | 38 / 3 | 6 / 11 |
| Original lexical ID repeated nine times | 0 / 6 | 3 / 6 |
| Initial byte repeated nine times | 0 / 11 | 5 / 17 |

The single-byte version generates identical code on every task. For the
shortest loss under full byte fallback, task `b1fce70fa00f78d1`:

> Implement solve(x) on an integer. Cap it at 8. Then take its magnitude. Return it.

Clock seed 17 ordinarily generates:

```python
def solve(x):
    x = min(x, 8)
    x = abs(x)
    return x
```

With only the first word encoded as bytes, it generates:

```python
def solve(x):
    x = x - 8
    x = abs(x)
    x = abs(x)
    return x
```

For input 10 the answer changes from 8 to 2. This is sensitivity to the
encoding and length of a prefix. It does **not** isolate absolute position
as the sole cause; repeated tokens and byte IDs are atypical training inputs.

On the corresponding 96 genuinely unfamiliar phrasings, all four unmodified
models score 0. Reducing every unknown alphabetic word to its first byte takes
mean input length from 107.77 to 67.21, yet the four scores are just 0/1 and
0/1. This discards information, and is a diagnostic rather than a fix.

## Reproduce

From the lab root with Python 3.12 and PyTorch 2.8 CPU, in fresh run folders:

```sh
python -m benchmark.generate
python -m unittest prior.test_lexical prior.test_augment
bash prior/run.sh lexical
bash prior/run.sh scalars
bash prior/run.sh strong
bash prior/run.sh strong-scalars
python -m benchmark.wording
python -m prior.oov --root prior/runs/strong
python -m prior.manifest
```

Set `PYTHON` for the shell runner if needed. One thread per training process;
`PRIOR_JOBS=2` optionally runs the two architectures concurrently.
The fresh-run recipe retrains all controls. The original lab used the same
random models under `architecture/runs/` as noted above; `prior.manifest`
accepts `--controls architecture/runs` for that layout. Model weights,
generated datasets and raw predictions remain local in ignored folders.

[Manifest](manifest.json) records input, script, report and local checkpoint
hashes; all final checkpoints were checked against metadata and the same
ordered vocabulary. Serialized checkpoint hashes identify these artifacts,
not a requirement that future PyTorch saves be byte-for-byte identical.
