# Score source-legal actions instead of freely spelling a short patch

No retraining or per-architecture special handling: enumerate all
approved token replacements with a unique, valid AST source site.
Encode the visible prompt once. Score the short complete candidates
in a batch, by summed generative log probability including EOS. No
hidden test, label, request-template parser or attempted code execution
is used to pick an output. Compare the same checkpoints under ordinary
greedy generation. [Protocol](CONSTRAINED_PLAN.md)

| Model; training wording | New dev phrasing: greedy, seeds 17 / 83 | Same: legal-candidate ranker, seeds 17 / 83 |
|---|---:|---:|
| Stencil; explicit | 60 / 53 | 107 / 105 |
| RoPE; explicit | 26 / 14 | 83 / 68 |
| Stencil; mixed | 81 / 79 | **119 / 123** |
| RoPE; mixed | 68 / 24 | 97 / 80 |

All scores are numbers out of the **same 136** one-token OCI-derived
development changes. Only one action is valid in 21/136, which both
rankers get by construction. The mixed rankers solve both outcomes
on 7 and 8 of 11 same-site numeric pairs for Stencil (seeds 17 and 83),
and 5 and 6 for RoPE. A valid action is not necessarily a
correct interpretation: compare the independent [practical request
audit](../edit_transfer/RESULTS.md), which does not establish a robust
advantage in choosing edits from natural instructions.

On one CPU thread making one prompt at a time, the 136 mixed, novel
prompts cost ~0.45–0.47 s for Stencil's constrained decode vs
~0.61–0.66 s for RoPE, including enumeration. Comparison to greedy
is ~0.95–0.98 s and ~1.27–1.31 s respectively for this per-request
timing (not the faster batched-greedy results elsewhere). A prompt has
at most seven candidates here. Do not extrapolate to larger grammars
or thousands of candidates.

```bash
python -m broad_edit_action.constrained --arch stencil --seed 17 --out unit-validation.json
```

[Exact counts and timings](constrained-validation.json)
