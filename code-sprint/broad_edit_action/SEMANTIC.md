# Wording diversity helps the small patch-action model

Same 3,029 distinct training edits and short atomic output actions,
same 136 development edit IDs, same ~0.477M model size and vocab.
Replace the wording of 1,537 training requests (chosen by ID hash)
with a semantic description that does not literally show the replacement
token. The original source and the actual target edit are unchanged.

| Method, seed17 | Literal dev | Semantic style used in mixed training | Different semantic phrasing | Train CPU s |
|---|---:|---:|---:|---:|
| Stencil action, literal training | 136 | 60 | 60 | 97.12 |
| Stencil action, mixed wording | 134 | 135 | 81 | 105.00 |
| RoPE action, literal training | 136 | 28 | 26 | 191.81 |
| RoPE action, mixed wording | 135 | 136 | 68 | 211.75 |

All columns are out of the **same 136** one-token edits. With the new
phrasing, semantic training solves both alternatives in 7/11 same-site
numeric pairs for Stencil and 4/11 for RoPE (vs 6/11 and 0/11 without
semantic training). With the template that was trained, Stencil/RoPE
solve both on 10/11 and 11/11. This is a more interesting outcome than
learning a literal token lookup, but the action space still contains
only a few approved token substitutions and a unique site.

This was a separate, predeclared editing-development study;
no new training or tuning on the closed synthesis tests.
[Full counts and same-site contrasts](semantic-validation.json)

## Replication with seed 83

Same frozen corpus, second seed. For the different semantic phrasing,
Stencil improves **53 → 79/136** and RoPE **14 → 24/136**; mixed models
on the exposed template both get 136/136. Both same-site numeric
variants succeed together in six of eleven pairs for mixed Stencil,
and zero of eleven for mixed RoPE (five and zero without the mixture).
Training CPU is 92.86 vs 187.90 seconds for the mixed models.
Thus wording diversity helps both seeds on these source-shaped
diagnostics, with different seed sensitivity for RoPE.

`bash broad_edit_action/mix_run.sh stencil 83` and the matching
`rotary` command use the same pinned training/evaluation prompts.
`python -m broad_edit_action.semantic_report` verifies token
exposure inside each pair and builds [two-seed counts](semantic-two-seed.json).
See [a different practical audit](../edit_transfer/RESULTS.md) for what
happens when the request does not simply refer to the old token.
