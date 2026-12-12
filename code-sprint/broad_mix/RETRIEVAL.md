# Nearest training code: an important non-neural baseline

Index train-only English word and character trigrams with TF-IDF, filter
to same function arity, pick one result using the prompt only. Return that
training function unchanged. The same guard as the model evaluation uses
positional calls; this method does not promise to preserve public parameter
names. No validation cases are used to choose the top-1 candidate.

| Vetted training pool | OCI dev /128 | MBPP dev /16 |
|---|---:|---:|
| Original primary, 1,169 functions | 42 | 1 |
| Stricter group-filtered control, 1,091 | 43 | 1 |
| Expanded strict training, 2,707 | 45 | 2 |

The control and expanded pools do not intersect the internal development
set by visible normalized prompt, normalized body, or its fine or coarse
Python skeleton. The copy result nonetheless works because different
descriptions and implementations can express the same broad operation.
A structure-disjoint split is not semantic-family-disjoint.

For reference, the initial 0.603M models on the original primary pool
passed 17/15/12 OCI dev tasks and 0/1/0 MBPP dev tasks (Stencil/RoPE/
RoPE+clock). A cheap retrieval baseline is stronger on this internal
distribution. It does not show generalization to arbitrary human problems;
the MBPP-dev slice is only 16 tasks. Oracle top-5 counts, where recorded,
are diagnostic and **not** deployable results because they know which
candidate passes the tests.
