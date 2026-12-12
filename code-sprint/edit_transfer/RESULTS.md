# Practical edit transfer: recognizing the request is the bottleneck

Eight hand-written programs with two separately requested changes each:
invoice cutoff and promotion eligibility, auction reserve and winner rule,
case-normalized export, retry policy, and other small utility behavior.
All 16 intended edits are supported by the same patch grammar. There are
no exact identifier/literal-normalized original or target structures in
the one-edit training pool. The shared source does not identify which edit
is requested: unchanged code and the other intended edit both fail the
same hand-written probes. [Fixtures and plan](PLAN.md) · [Frozen cohort](frozen.json)

| Checkpoint | Explicit, greedy → constrained (/16) | Natural, greedy → constrained (/16) | Both natural instructions solved, constrained (/8) |
|---|---:|---:|---:|
| Stencil 17, literal training | 16 → 16 | 2 → 5 | 0 |
| Stencil 17, mixed wording | 15 → 15 | 4 → 5 | 0 |
| Stencil 83, literal training | 16 → 16 | 1 → 6 | 0 |
| Stencil 83, mixed wording | 15 → 16 | 2 → 7 | 1 |
| RoPE 17, literal training | 16 → 16 | 0 → 8 | 0 |
| RoPE 17, mixed wording | 16 → 16 | 1 → 4 | 0 |
| RoPE 83, literal training | 16 → 16 | 0 → 5 | 0 |
| RoPE 83, mixed wording | 16 → 16 | 0 → 6 | 0 |

All greedy variants solve neither request pair together. The constrained
decoder prevents syntax/grammar failure, but each task has two to five
legal possibilities. For perspective, a uniform pick from the same
source-legal candidate list has an expected **5.43/16** edits correct
and **0.99/8** complete pairs (independent draws). This is a post-hoc
reference, not test-based candidate selection or a significance test.
The tiny audit cannot establish improvement over the simple baseline.

Example: on an invoice function, “A member who spends exactly the
qualifying amount now gets the discount too” calls for `> → >=`;
“the promotion is now for visitors rather than members” on the
*same code* calls for `== → !=`. Enumerating legal code edits works;
the missing part is reliably picking the right meaning. All predictions
were made from visible code and text only. Compared with the literal
control, almost all loss comes from understanding natural requests, not
an inability to emit these target actions.

[Results](validation.json) · [Uniform candidate diagnostic](diagnostic.json)
