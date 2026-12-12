# Prospective log-distance second read

**Development protocol, fixed before training the variant.** No MBPP or other
external evaluation data enters this check. Earlier pipeline and mixed validation
results motivated it; this is not a new held-out evaluation.

The original stencil adds a penalty of `p = 0.25 * |source clock - decoder clock|`
to the cost of each attention lookup. Keep the first read unchanged; on the
second only, replace `p` by `log1p(p)`. For a gap of 128, the prior factor changes
from exp(−32) to 1/33. The derivative at zero stays the same. No extra learned
parameters, gates, labels or compute budget are added; the elementwise operation
itself can cost time. Hypothesis: more distant content becomes usable even if
the clock misses the nominal alignment. Risk: a weaker prior loses track of
nearby repeated instructions.

- Compare against ordinary stencil trained on identical mixed data. The split
  hashes, paired settings and greedy generation are those in
  `stencil_plan.json`. Both seeds 17 and 83, 1,800 updates, width 128,
  eight numeral slots, no argument slots. No augmentation. Use final
  checkpoints only; do not select a seed or checkpoint by these results.
- Score the same 768 non-repair validation prompts with the bounded evaluator.
  Never feed challenge labels, expected answers or cases into the model. Include
  the clean generation, not only prompts the original model already solves.
- Primary diagnostic: add **32 source tokens before the prompt**. Secondary
  checks: +16 and +128 before, +32 after. To avoid a new lexical, numerical or
  answer cue, one 16-token block is the known words
  `Write the full function for the inputs.\n\n`. Repeat it 1, 2 or 8 times.
  The suffix control moves exactly the same IDs to the end of the source.
  Keep all original numeral bindings, including slot identities. All prompts
  and generated solutions remain unrestricted by syntax templates.
- Report clean and perturbed pass counts, per-ID paired gains and losses,
  exact and syntax counts, generated token budgets and timing. Split scores
  by synthesis vs control flow and unfamiliar wording. Preserve per-ID checks
  locally; no test-split rows or weights in public files.
- This is a deliberately artificial location stress, **not** a demonstration
  of long-document comprehension or natural language transfer. Consider a
  follow-up only after measuring the clean-vs-shifted tradeoff.
