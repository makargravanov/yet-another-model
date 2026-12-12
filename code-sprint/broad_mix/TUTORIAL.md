# Does a short English tutorial phase improve coding at fixed update count?

Stencil width128, same train-only 1,024-token vocabulary and seed17.
The tutorial text comes from the pinned CPython English tutorial
(184 prose-designated chunks, some containing code examples).
We compared 1,800 paired English→Python updates against 320
prefix/continuation updates and 1,480 paired updates. Both vocabularies
include the same tutorial text. No external checks during training.

| Schedule | OCI internal dev /128 | MBPP dev /16 | Synthetic dev /1146 | CPU s incl. continuation |
|---|---:|---:|---:|---:|
| All paired examples | 22 | 0 | 675 | 279.36 |
| Tutorial first | 21 | 0 | 675 | 255.90 |

This is a fixed optimizer-step comparison, not equal source/target token
exposure or equal CPU. The tutorial continuation phase did not improve
this model on independent English instructions. It also replaced
some paired work, rather than adding arbitrary extra compute. Do not
generalize this one small tutorial-domain trial to the utility of language
pretraining at other data scales. Distinct from the earlier tiny synthetic
warmups and the separate lexical embedding initialization.

[Run metrics](tutorial-validation.json) · [Continuation phase](tutorial-prephase.json)
