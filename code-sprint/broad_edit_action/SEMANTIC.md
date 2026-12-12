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
