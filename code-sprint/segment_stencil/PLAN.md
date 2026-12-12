# Frozen development-only source-lane experiment

Question: can an extra program serve as content memory without interfering
with the alignment of the English request? This is a paired follow-up to
a poor unsegmented long-context retrieval run. The old run and its metrics
are historical context only, **not** the control for this comparison.

- Fix the existing strict 2,707-function train index, its top related
  example per prompt excluding same ID and source group, the 70% mixed
  12,746-row training file, and the original expanded training vocabulary.
  No new retrieval, filtering or target selection during optimization.
- Both arms replace only the retrieval NOTE at source tokenization by
  one ASCII record separator byte. Bindings use the original prompt
  (same target IDs as the old run); both arms use the **same** new length
  buckets. All unhinted examples are unchanged.
- Marked control: original Stencil treats the marked concatenation as one
  tape. Segmented: treat the separator as request EOS. Block source stencil
  neighbors across the boundary, pool and first-read only the request.
  The second read sees both lanes: same clock penalty on request positions,
  no positional penalty on any hint token. No new parameters. With no
  marker, call the original model unmodified. No additional variants.
- Seed 17, width 128, vocabulary 1,024, symbols 8, argument slots 4,
  603,366 parameters per arm, AdamW baseline schedule, batch 24,
  1,800 updates, one CPU thread each. Validate NLL every 300 steps;
  report only the **final** checkpoint for free generation. Require identical
  seen examples, source and target token budgets and initial state.
  The recovery guard fingerprints the original engine and custom source.
- Primary metric: guarded functional pass on all 128 hinted broad development
  prompts. Secondary: same tasks without hint, 16 MBPP development tasks
  with and without hint, paired gains and losses, especially when simply
  copying the hint fails. Greedy full definitions with no forced signature,
  one attempt per input, batch 48, cap 192 tokens. No official tests,
  no native execution, no reranking or reference-dependent decoding.
  Compare hint AST copies, CPU and cache. This is a single-seed diagnostic.
- Verify no-hint parity, cache, source isolation, train/candidate integrity
  and source hashes before launching the pair. Keep checkpoints and all
  per-example caches out of version control.

