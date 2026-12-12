# Natural language transfer: matched-size pilots

Data: filtered MBPP official training 64, validation 16, held-out 113.
See [filter and attribution](../benchmark/MBPP.md). Only train participates
in vocabulary fitting, training or retrieval indexing. No use of previous
external test prompts or answers. The main validation is the 16 checks,
not full MBPP; results of one seed in so small a set are exploratory.

## Mixture

Replace exactly 20% of the merged synthetic epoch with train-only MBPP
English→Python pairs, spread uniformly through positions from one fixed seed.
Keep training row count, sampling, output generation, main optimizer settings,
model width and vocabulary identical within each paired comparison. Train
and validation hashes are recorded. Length differs, so actual token/CPU
budgets are reported and not presented as strictly identical.

The learner receives the canonical callable signature and task description
but never cases. Greedy one-shot generation produces complete definitions;
the evaluator uses positional probes and the normal bounded interpreter.
`python -m natural_mix.retrieval --out /tmp/mbpp-retrieval.json` is a
development-only comparator that copies the closest same-arity training
function with prompt TF-IDF; only its first decision is a deployable metric.

## Argument identity

Hypothesis: a small model spends avoidable computation spelling fresh context
identifiers. Allow the first four names in an explicitly supplied `solve(...)`
signature to carry stable positions A–D, analogous to prompt-numeral slots.
The prompt prose itself is unchanged: `a` in “a sequence” is not a parameter.
The same representation serves every arity and decoder, not a syntax repair.
Any bound slot in the output decodes back to its exact public spelling; an
unbound slot decodes to an invalid marker as for numeric bindings.

Matched arm reserves the same four embeddings and has identical shapes (and
initial RNG), but never binds them. Thus no difference in parameter count.
Compare at width 96, 1,800 updates, seed 17 before any held-out evaluation:

```bash
python -m benchmark.mbpp --offline
python natural_mix/prepare.py
bash natural_mix/run.sh rclock control 17
bash natural_mix/run.sh rclock mixed 17
bash natural_mix/arg_pair.sh 17
```

Secondary validation: rename explicit arguments to hash-derived unfamiliar
spellings. Exclude cases where the original names occur in the prose (544 of
1,146 mixed validation and 11 of 16 natural validation remain). This compares
identical perturbed input across both arms, separates exact public signature
fidelity from functional equality and does not change hidden cases. The
existing numeric slot permutation also changes when the prompt changes, but
is the same in both arms on each fixed prompt.

Secondary decoding diagnostic: all model weights and prompts held constant.
Mask only output IDs reserved for local numerals or formal names that
are **undefined in that input**. Ordinary byte/word IDs are unchanged,
no constraints on Python grammar, plans, expected outputs or selection
among alternative programs. Report masked and unmasked validation side by
side. Starting control error motivating the probe: every initially
unseen MBPP-dev prompt triggered malformed output, frequently because of
an unbound numeric slot. This is post hoc development, never an update to
the previously frozen public or synthetic test score.
