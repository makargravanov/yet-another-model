# Appending a related function did not improve small full-code generators

Strict 2,707-task training index, same examples, targets, width128 and
1,800 updates for the two architectures and corresponding controls.
A retrieved training function is appended to the task, with exact
same self/coarse-group exclusion for both architectures. Model weighs
nothing about guard outcomes at inference. The direct no-context
checkpoint is trained without snippets; "no hint" on the contextual
checkpoint measures a separate distribution change.

| Method | OCI internal dev /128 | MBPP dev /16 | Train CPU s |
|---|---:|---:|---:|
| Fixed copy of retrieved top hit | 45 | 2 | none |
| Stencil, ordinary training | 17 | 0 | 313.25 |
| RoPE, ordinary training | 17 | 1 | 434.47 |
| Stencil, train + decode with snippet | 8 | 1 | 420.52 |
| RoPE, train + decode with snippet | 8 | 0 | 669.90 |
| Stencil, contextual checkpoint but no snippet | 1 | 0 | same checkpoint |
| RoPE, contextual checkpoint but no snippet | 0 | 0 | same checkpoint |

Among 45 broad tasks where the supplied candidate itself works, the two
context generators solve 6 and 7 respectively. On the other broad tasks,
Stencil solves 2 and RoPE 1 with the hint present; that does not prove
they edited the candidate rather than synthesizing separately. Neither
model solved an independent MBPP-development task with a failing hint
provided. These are one-seed development results, not sealed test outcomes.

The proposed improvement isn't to add more text. The next controlled
comparisons let a model explicitly return a short, compatible `COPY`
action, or change which source representation can influence each read.
Neither conclusion follows from this experiment alone.

[Model scores](context-validation.json) · [Hint-conditioned outcomes](context-effects.json)
