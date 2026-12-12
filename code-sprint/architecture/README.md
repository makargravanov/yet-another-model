# Query-directed English → Python experiments

Run these commands from the directory containing `architecture/` and
`benchmark/`. Requires Python and PyTorch (tested with Python 3.12 and
PyTorch 2.8 CPU). Synthesis input is an English prompt, not unit tests, operation
labels, a skeleton or a partially written function. Mixed runs also train
on repair prompts containing a complete, faulty implementation. At inference we generate
one full solution greedily, without inspecting its behavior, repairing it or
forcing any Python tokens. Only output PAD and BOS are suppressed.

## Reproduce a paired run

```sh
python -m benchmark.generate
python -B -m unittest architecture.test_architecture
for model in clock rotary; do
    run="architecture/runs/strong-$model-17"
    python architecture/train.py \
        --train benchmark/data/train.jsonl --val benchmark/data/val.jsonl \
        --model "$model" --seed 17 --batch 24 --steps 1200 \
        --val-every 200 --snapshots 400 600 800 850 900 950 1000 1050 1100 1150 \
        --out "$run"
    python architecture/generate.py --checkpoint "$run/last.pt" \
        --input benchmark/data/val.jsonl --output "$run/val.jsonl"
    python -m benchmark.evaluate benchmark/data/val.jsonl "$run/val.jsonl" \
        --out "$run/val-summary.json" --details "$run/val-scores.jsonl"
done
python architecture/match_cpu.py architecture/runs/strong-clock-17 \
    architecture/runs/strong-rotary-17 --val benchmark/data/val.jsonl \
    --out architecture/runs/matched-17
```

Repeat with a fresh seed and a fresh output directory. Alternatively,
`bash architecture/run_pair.sh TAG MODEL SEED [extra train arguments]`
trains **one** member and scores it on validation. Set the environment variable
`PYTHON` if needed. No weights or local runs should be committed.

Every run saves SHA-256 fingerprints of train, validation and optional corpus
files, parameter counts and runtime settings to `config.json`. Training emits
one JSON object per event to `events.jsonl`, writes `last.pt` after each
validation and `best.pt` on lower teacher-forced validation loss. **Use final
step `last.pt` for equal-update comparisons**, not whichever checkpoint scores
best on a downstream test. Confirm the final step in the event file.

`match_cpu.py` picks the latest saved checkpoint on each side at or below
the lower final training CPU time, without looking at the scores. A dense set
of snapshots makes this approximation closer. Report the actual times and
steps; the faster run can be further along its fixed LR schedule. CPU figures
include minibatch production and optimizer work, not process startup,
validation, file serialization, or generation. The generation CLI writes
separate timings and token counts to `OUTPUT.metrics.json` (includes prompt
encoding and decoding). Batch completion waits for the longest output in that
batch. Lengths, early stopping and machine load influence speed; use fixed-token
measurements before claiming faster inference.

## What is compared?

- **memory**: two one-way GRUs encode the prompt in opposite directions, with
  explicit per-example reversal of the unpadded prefix. The decoder's first GRU
  reads the prompt tape by content. A second GRU consumes that context and
  refines the read. A learned soft cursor can shift the previous first-read
  attention distribution by up to two source tokens either way. This is a soft
  prior, not a hard window. Both full reads remain dense.
- **nocursor**: no local shift, same two content reads. It changes parameter
  count and random initialization very slightly, so compare several seeds.
- **clock**: instead of a cursor, the prompt and decoder independently predict
  a nonnegative rate per token from their hidden states. Each rate lies between
  0.03 and 1.97. A cumulative sum turns rates into addresses. Both reads
  subtract `0.25 * abs(source_address - target_address)` from their logits.
  This lets a verbose description and a shorter code expression align in a
  learned coordinate system. The target coordinate uses only emitted prefix
  tokens and never the final solution length. A content match can still override
  that penalty. This favors ordered transformations; reordered prompts are a
  necessary counterexample.
- **diagonal**: replace both learned rates by 1. **paced**: initialize the
  projections to zero (unit steps), constrain rates to 0.4–1.6.
- **dual**: use two learned gates from the mean encoded prompt and the current
  decoder state. The first scales the bounded coordinate penalty, the second
  blends that penalty with the alternative cursor prior. No task labels,
  hand-written operation detector or external routing decision are supplied.
- **stencil**: replace both bidirectional and decoder GRUs with two local
  mixing layers per stream. The decoder sees only current/past features at
  offsets 0, −1, −2, −4 and −8. A single pooled source summary, two full tape
  reads and the bounded learned clock remain. Apart from the cumulative
  position scalar, cached target features are limited to eight per layer.
- **transformer** and **rotary**: dense pre-layer-normalized encoder–decoder,
  two blocks on each side, four heads, GELU, causal target self-attention and
  cross-attention at each decoder block. `transformer` has additive sinusoidal
  positions, `rotary` uses rotary positions in self- and cross-attention and
  no additive positions. A KV cache supports one-token generation. Both use
  PyTorch SDPA. `rclock` keeps rotary positions and additionally biases cross-
  attention with the bounded clock; its target rates use input token embeddings
  rather than recurrent states, a hybrid control.
- The default recurrent budget uses width 96. Transformer width is about
  two-thirds of this, rounded for four rotary heads, and FFN size is solved
  from parameter counts including embeddings and biases. At a 405-token
  vocabulary, the main clock uses 305,282 parameters vs 305,572 in the
  Transformer. Matching parameters and training examples is not matching FLOPs.

Training is teacher-forced cross-entropy over all code tokens and EOS. No
prediction loss is applied to padding or prompt tokens. Prompt and target
embeddings and the output projection share weights. Batches follow the same
seeded shuffle, local length bucketing, AdamW, clipping and warmup/cosine
schedule. The default generation cap is 192 code tokens. Validation task
scores come **only** from the bounded evaluator in `benchmark/`, not from
executing model code. Passing finite probes is not proof of program equivalence.

## Controlled options

- `--symbols 8`: represent up to eight distinct decimal numeral spellings as
  reversible local slots. A deterministic permutation derived solely from
  the prompt assigns slot IDs. The same source map encodes the answer during
  training and decodes the generated IDs at inference. IDs not assigned by
  the prompt decode to a visible invalid character. Remaining numerals use
  ordinary digits. This **obscures numeric magnitude** and helps copying; it
  does not demonstrate arithmetic understanding. Use the same switch on both
  sides. Do not mix this mode into tests intended to isolate position only:
  changing wording also permutes the slot IDs.
- The ordinary lexer learns frequent lexemes from training prompts and code
  only; whitespace is retained, digits split individually, other spellings
  fall back to UTF-8 bytes. `--vocab-train` selects a fixed training split for
  vocabulary fitting when varying an augmented training file.
- `--pretrain corpus/cache/pretrain-balanced.jsonl --presteps 320`: include
  these non-benchmark texts in vocabulary fitting, then train on independently
  sampled contiguous prefix → continuation windows from those rows, up to 48
  tokens on each side. Do not train EOS at artificial crop boundaries.
  Restart Adam and the LR schedule for the task phase. The proper control sets
  `--presteps 0` with the **same corpus path** (same vocabulary). This adds
  training compute, unlike an equal-total-CPU comparison.
- `--move-header 0.5`: for pipeline training prompts, probabilistically move
  the initial sentence or colon clause containing a signature to the end and
  terminate it with a period. This leaves operation order unchanged. It is
  an **exposed** order change, not zero-shot order transfer. `--byte-rate 0.15`
  decomposes multi-letter source words into their UTF-8 bytes stochastically
  during training. These perturbations happen after length bucketing, under
  independent RNGs, so targets and batch order stay identical. Byte fallback
  can increase source length and computation.
- `--init lexical|shuffled` calls the optional sibling lexical-initialization
  experiment. Default `random` has no such dependency.

## Architecture diagnostics

- `--address-loss 0.1` is optional and **off by default**. During task
  training only, add 0.1 times the mean squared log-ratio of the source and
  target terminal positions. Terminal indices use unpadded training lengths
  **only after** predicting the logits. Neither inference nor the read scores
  receive an oracle length. This is a separate supervision experiment.
- `python architecture/coordinates.py --val DATA --out REPORT RUN ...` measures
  terminal positions on teacher-forced validation examples and the two mean
  gates where available. This diagnoses alignment; it does not measure free
  generation, and an observed mismatch alone is not a causal explanation.
- `python architecture/timing.py` times random, fixed-length token streams
  shared across architectures. It reports the prompt tape separately from
  decoder cache bytes. Timings use CPU medians, not a graphics accelerator.
- For mixed training, `bash combined/run.sh MODEL 17 128 1800 RUN --symbols 8`
  is the common entry point, with optional `--address-loss 0.1`.
  `python architecture/mixed_report.py --val combined/cache/val.jsonl
  --reference ROTARY_RUN --out REPORT RUN ...` verifies matching budgets,
  compares validation predictions by ID, and retains short disagreements.

See [pipeline validation notes](OBSERVATIONS.md) and [mixed validation
notes](MIXED.md) for scores, examples, the seed selection rule and the
stronger controls. Run both test modules with:

```sh
python -B -m unittest architecture.test_architecture architecture.test_diagnostics
```

## Local reader and alignment follow-ups

- [STENCIL.md](STENCIL.md): local layers instead of recurrence, fixed
  mixed validation, replay and CPU timing.
- [TAIL.md](TAIL.md): an isolated logarithmic second read and a known-length
  diagnostic for source coordinate displacement.
- [ANCHOR.md](ANCHOR.md): infer the clock origin from a visible signature
  and give RoPE controls the same side information. Helps *before* a task,
  not in the middle or with reordered instructions.
- [GATE.md](GATE.md): adding a trainable content-only fallback to the
  second stencil read did not solve mid-instruction displacement.

These follow-ups reuse validation rows, not a new held-out evaluation.
Run all local architecture tests with
`python -B -m unittest discover -s architecture -t .`.
