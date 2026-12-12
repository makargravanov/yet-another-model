# Compact edit actions: a useful, narrow architecture win

An English edit request and the original Python function are visible.
Both ~0.477M models emit `PATCH OLD TO NEW`. A fixed parser replaces the
one uniquely occurring allowed source token; it sees no expected new token
from the judge and cannot run arbitrary code. All 3,029 train targets
round trip exactly. Evaluation uses the same 136 held-out OCI-derived
changes (85 source functions) in three English renderings, not 408
independent tasks, and checks behavior of the compiled function.

| Model, seed | Explicit request | Reworded explicit | New token not stated | Train CPU s |
|---|---:|---:|---:|---:|
| Stencil, 17 | 136/136 | 135/136 | 60/136 | 97.12 |
| Stencil, 83 | 136/136 | 136/136 | 54/136 | 96.43 |
| Plain RoPE, 17 | 136/136 | 103/136 | 28/136 | 191.81 |
| Plain RoPE, 83 | 136/136 | 59/136 | 54/136 | 198.46 |

Both 476,874- and 476,808-parameter networks output 1,904 decoding tokens
per 136 requests. On semantic phrasing, Stencil greedy decoding costs
0.41/0.44 s over all requests on one shared CPU thread, RoPE 0.75/0.73 s,
and an additional ~0.01 s for the deterministic patch compiler.
This is a fixed CPU workload, not GPU throughput.

Concrete example: given a function taking integers and keeping values
with `number >= 0`, “Make the ≥ comparison strict” on
`[0,2,4,6,8]` should give `[2,4,6,8]`. Seed17 Stencil emitted
`PATCH >= TO >`; the matched RoPE tried to replace an unrelated string method.
On another task a product initialized at 1 should start at 3 when told
“increase the integer literal 1 by two”; Stencil did that while seed17
RoPE chose 2 instead.

Important counterevidence: on 11 pairs requiring **different changes to
the same number at the same site** under semantic phrasing, no model solves
both members of any pair. The stronger Stencil is still unreliable on
ambiguity requiring a genuine semantic choice. And a simple deterministic
parser already solves every literal/reworded literal request in this
constructed grammar. This is a result about structured editing and
robustness to a narrow wording change, not independent code synthesis.

Full-function regeneration reverses the internal ranking in the seed17
comparison: Stencil/RoPE 126/131 explicit, 86/122 reworded, and 5/27
semantic, at ~203/349 CPU s. The representation and what the model
must reproduce matter as much as the nominal architecture. Consult the
separate broad-edit report for that baseline.
[Counts, timings, same-site controls](two-seed-validation.json)
