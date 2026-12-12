# Larger English→Python exposure

Hypothesis: more independent *algorithms and requests*, rather than more
replays of dozens of functions or more parameters, improves transfer.
The proposed extra corpus is a checked train-only subset of the pinned
NVIDIA OpenCodeInstruct release. Its English specifications are
model-generated, not human-written; MBPP train remains human-sourced.
Admission and deduplication are specified by the source adapter.

Repository test prompts are never used as training material. Compare these
datasets and report them separately:

1. **Broad internal validation:** hold out whole normalized AST skeletons
   from the source originally distributed for training. Normalization removes
   local identifier spellings and literal values, retaining repeated-name
   relationships, control-flow and operation identities. It cannot certify
   absence of all semantic near-duplicates.
2. **External MBPP development:** original 16 guard-compatible val examples,
   no change from the preceding study.
3. **Mixed synthetic development:** same 1,146 examples as earlier runs.
4. **Official MBPP test slice (later):** original 113, opened only after
   choosing a frozen comparison; not an official MBPP score.

First paired run: stencil vs RoPE+clock (and plain RoPE if budget), width128,
seed17, 1,800 updates, identical vocabulary and per-example budget. Each
uses mixed synthetic training with 70% of fixed epoch slots replaced by
checked natural/broader English→Python examples. Both receive 8 reversible
numeral IDs and 4 reversible argument IDs. Report decided decode rules and
parameters, training source/target token counts, CPU, and greedy exact
functional pass rates. This can demonstrate useful transfer, not universal
superiority. If a pair wins only on internal validation, treat it as
within-dataset evidence and do not claim independent coding ability.

```bash
python -m broad_mix.prepare --broad benchmark/cache/oci/checked.jsonl
python natural_mix/prepare.py --natural broad_mix/cache/broad-train.jsonl \
    --fraction 0.70 --out broad_mix/cache/mixture
bash broad_mix/run.sh stencil
bash broad_mix/run.sh rclock
```

## Additional development controls

- **Body-only completion at inference.** Give the decoder only the exact,
  explicitly requested public `def solve(...):` line from the English input.
  Free generation of the rest, same total token cap including the supplied
  line, no expected result, tests, reference, syntax filters or reranking.
  This is a separate practical task from generating the full function.
- **Canonical local names in training outputs.** Preserve input prose and
  public signature, statically alpha-normalize provably safe local bindings,
  keep all cases and IDs unchanged. Both arms get the same augmented
  train-only vocabulary covering both target spellings. Same train rows,
  seed, model, width and update budget. Shorter target encodings may change
  token count and length-bucketing, so report CPU and number of tokens and
  use functional rather than exact strings for the primary comparison.

## Parameter scaling gate

If any complete width-128 primary run reaches at least 8/128 on the
structurally grouped internal development set or at least 1/16 on MBPP dev,
run all three architecture arms again at width224, approximately 1.67M
trainable parameters, unchanged steps/seed/vocabulary/data. This gate
uses development metrics only. Preserve all three results, even if worse.
This is scaling at fixed exposure, not at equal compute across widths.
If the gate fails, spend time on data/conditioning rather than blindly
increasing parameter count.

## Tokenizer variant

A lossless hybrid reserves up to 128 vocabulary rows for byte-derived
pieces of identifiers missing as whole tokens. Train-only, deterministic
frequency-weighted adjacent merges within each such lexeme; keep
UTF-8 fallback and public numeric/argument bindings. No new parameter
rows: lexical and hybrid both have 1,024 entries. The baseline uses
whole lexical units plus bytes. Stencil width128, same seed17 and 1,800
steps under identical source rows and targets; token counts and resulting
batch bucket channels can differ. The quality metric remains actual
execution in the guard, not shorter text. See [static token counts](token-counts.json).

## Budgeted English tutorial continuation

On Stencil width128, compare 1,800 paired English→Python updates with
320 prefix→continuation updates on the pinned Python tutorial (184
English-prose chunks that can contain tutorial code examples) and 1,480
paired updates. Both fit the *same* 1,024-token vocabulary including the
tutorial, use the same seed and restore the stage-specific optimizer
schedule, and get 1,800 total updates. This is a fixed update tradeoff,
not equal CPU seconds, data tokens, or paired exposures. No continuation
from a validation or test source. Existing short toy pretraining runs are
reported separately; this pilot targets broader English training.

## Closing the test

The official-role 113-case slice remains sealed during development.
After completing the planned base- and expanded-data comparisons,
freeze all intended final checkpoints with `broad_mix.freeze_mbpp` and
the pre-existing MBPP data checksum. Include all predeclared baseline
families within a cohort; do not cherry-pick by previous held-out
results. Then invoke `reports/eval_frozen.py` exactly once per checkpoint
under full-function greedy generation and the ordinary guard. Keep
the held-out scores separate from 128 internal OCI and 16 MBPP-dev
results. Do not iterate based on those held-out predictions.

## Prompt-only retrieval control and optional context

TF–IDF on train-only words and character trigrams; rank same-arity training
functions using only the supplied prompt. Copying one answer is a separate
non-neural baseline. Top-5 chosen by a hidden evaluator is diagnostic only.
It already outperformed the direct-generation pilots on internal OCI dev;
this establishes that exact structural split alone is not semantically
disjoint.

For retrieval-conditioned training, append one eligible (≤720-byte) related
training snippet to each natural example, keeping the task, supervised code,
tests, sample order and vocabulary fixed. Exclude the example itself and all
training examples in its coarse group. Derive validation hints only via
the same read-only training index, no reference answers or probes. The
condition changes source length and computation; compare at equal updates
to the expanded-data no-context baseline and report CPU/token counts.
Run Stencil and plain RoPE equally; report outputs without hints separately.
