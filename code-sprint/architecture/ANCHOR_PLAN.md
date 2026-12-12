# Signature-anchor diagnosis, validation only

This is a post-hoc follow-up to the failed 32-token prefix probe in TAIL.md.
The details below are fixed before running the comparisons. The comparison
is not part of any held-out stage; no MBPP or other external data.

- Freeze both final seeds (17/83), no more training. Pipeline width 96
  stencil with 8 numeral slots (384 validation prompts). Mixed width 128
  ordinary stencil and log-tail with 8 slots (768 non-repair validation
  prompts). Actual prompts are unchanged in the comparison between
  interventions. No use of split labels, supplied answers, input IDs or
  perturbation metadata to generate programs or choose a displacement.
- From the training prompts only, determine the median token position of
  the name in a single explicit declaration such as “Write solve(x)”.
  The method is deliberately narrow; require a unique plain signature
  following Write, Implement or Define. Skip ambiguous calls, duplicate
  signatures, unsupported syntax and any tokenization ambiguity.
- On a complete visible input, once per sequence, compute the position
  of this name minus the train median. For positive excess d, subtract
  the learned source clock ticks for source positions 1 through d from
  all source addresses. Keep BOS, all words, keys, values, attention masks,
  summaries, target clocks and weights unaltered. Use the complete input
  to bind numeral slots (no binding oracle).
- Compare to unmodified generation on identical complete inputs. The
  untouched validation prompts must replay original predictions exactly.
  The main stress is 32 neutral source tokens prepended, randomized per
  prompt. Also 16 and 128 before, 32 after, 32 mid-task after the first
  instruction delimiter, plus a short preamble containing unfamiliar
  words. No mid-task interpolation of the algorithm; insert only after a
  punctuation mark. Use the same 32-token block when comparing positions.
- All randomized blocks use only vocabulary shared by both training sets:
  independent choices of "Write the result.", "Return the result.",
  "Write and return.", "Implement and return." followed by two line breaks.
  Seed each sequence from SHA256 of an experiment tag and the original
  visible prompt; use successive 8-token blocks. Check actual token counts.
- Include the 96 matched familiar/reordered pipeline prompts from
  benchmark.wording. These isolate a key failure case in which real task
  instructions appear *before* the signature. Also replay the original fixed
  preamble of TAIL.md on mixed width 128 with fresh bindings.
- Report guarded pass counts, per-ID paired changes, anchor activation
  counts, greedy budgets, timings, opposite examples and failures. No claims
  about transfer to unrestricted prompts. Keep full predictions local.

