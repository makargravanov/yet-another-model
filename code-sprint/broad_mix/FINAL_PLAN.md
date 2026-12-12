# Closed tests: prospective checkpoint groups

The main independent tests are (a) a 113-task guard-compatible official-role
MBPP slice and (b) the 40 independently authored practical English tasks.
The latter is an assistant-authored locked suite, not a human benchmark.
Neither set contributes to training, vocabularies, architecture fit,
selection, or retrieval indexes. See individual source and checksum docs.

Primary direct-generation checkpoints, when corresponding training jobs
finish within the sprint window:

1. Original 70% broad mixture: Stencil, RoPE, and RoPE+clock, width128,
   fixed 1,800 updates, both seeds 17/83. Width224 cohort repeats the three
   at seed17; no optimizing widths on held-out outcomes.
2. Strict extended natural pool: Stencil and plain RoPE, width128, 1,800
   updates (both small control and expanded), seed17. Also test both
   expanded longer-budget comparison checkpoints at 4,500 updates if finished.
3. Separately, retrieval-context Stencil versus plain RoPE, same expanded
   train set and vocabulary and 1,800 updates, seed17. Use the same
   pinned train-only index and prompts for each. Report full-function
   results separately from direct generation, and include the same
   read-only top-1 copy baseline. This is not a test of architecture alone
   relative to any run given less information.

Do not open test predictions prior to recording exact weights, input-only
and score-set checksums, and settings of the paired complete models.
Record trials still missing at freeze. Each later evaluation uses one
greedy output, same total cap, no held-out plus best-of sampling, no
native execution. Judge functional correctness with the bounded interpreter.
Development displays separately show provisional intra-source generalization.

Optional optimizer robustness cohort uses a symmetric learning-rate grid
predeclared in [TUNE_PLAN.md](TUNE_PLAN.md). If completed before sealing
the tests, include the two development-selected endpoints in a separate
tuned comparison rather than replacing the original untuned results.

The separate learned retrieval-order control uses the already designated
seed17 and k=10 (three independently trained development rerankers assessed
stability but did not change this selection). Freeze its weight hash and
same train-index and prompt-only hashes. Compare one lexical top hit to
one reranked hit from those ten, both evaluated as returned code. Keep
official-role test and independent practical tests distinct. Report no
generator equivalent claim for picking a subroutine from a stored index.

The producer is `python -B -m broad_mix.seal_final --out DIR --tuned
broad_mix/tuned-selection.json`. It creates prompt-only/context files locally
and four compact JSON manifests. Publish **only** the manifests and record
the verified repo head before running `broad_mix/eval_closed.sh DIR RESULTS`.
The runner rechecks digests and can reuse finished eval folds. The independent
contrast summary counts neither/one/both for each of the four paired
requirements; this is descriptive, not selection evidence.
