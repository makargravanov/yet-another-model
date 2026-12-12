# A COPY action doesn't solve the adaptation problem

Use the same retrieved input, fixed vocabulary, seed and 1,800 updates as
the raw retrieval-conditioned experiment. A working compatible training
hint gets the `COPY` target; the other targets remain full source.
This is **training labels only**. Inference decodes one token action or
one full generated program without knowing any test result. The public
formal-name requirement still applies to an expanded copy.

| 0.603M model + context | OCI dev /128 | MBPP dev /16 | Train CPU s |
|---|---:|---:|---:|
| Stencil, ordinary full generation | 8 | 1 | 420.52 |
| Stencil, can emit COPY | 12 | 0 | 419.10 |
| RoPE, ordinary full generation | 8 | 0 | 669.90 |
| RoPE, can emit COPY | 8 | 1 | 696.60 |
| Non-neural top hit unchanged | 45 | 2 | none |

Stencil asks to copy on 16 of 128 and 1 of 16 tasks; RoPE on 1 of 128
and none on MBPP dev. A small synthetic action alone does not teach a
reliable decision about when an available function satisfies a problem.
Exact program typing, functionality and separate selection are different
problems. The nearby source-lane experiment has its own marked-input
control and is not included in this table.

[Run counts](copy-edit-validation.json) · [Action diagnostics](copy-edit-actions.json)
