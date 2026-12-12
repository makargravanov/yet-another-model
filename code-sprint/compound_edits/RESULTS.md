# Two edits reward decomposition, but only with familiar wording

Same 29 source-disjoint development tasks under three prompt renderings.
Each task needs both edits to pass all ten guard probes; doing just one,
or leaving the source unchanged, fails. Models have ~0.477M parameters.
The paired joint training uses the same 619 tasks, 1,200 updates, seed 17,
3,917,012 source tokens and 771,390 target tokens.

| How the two actions were obtained | Literal | Reordered literal | Both replacements described, not quoted | Train CPU s |
|---|---:|---:|---:|---:|
| Joint Stencil | 26 | 21 | 21 | 89.84 |
| Joint RoPE | 29 | 28 | 24 | 172.37 |
| Pattern matching for literal grammar | 29 | 29 | Not applicable | No training |

On the semantic prompts, Stencil produced 22/29 programs accepted by the
compiler (21 passed); RoPE produced 28/29 (24 passed). The Stencil speed
advantage holds, its one-edit accuracy advantage does not carry over to
joint decoding.

**Factorized diagnostic.** The same two instructions are explicitly given
as independent prompts over the same original source. No action targets
or test outputs are supplied. Score the two generated operations atomically
against the original token locations. This is an easier interface than
asking a model to split arbitrary prose.

| Single-action training, seed 17 | Stencil, known semantic phrasing | RoPE, known | Stencil, new phrasing | RoPE, new |
|---|---:|---:|---:|---:|
| Literal only | 4 | 1 | 3 | 2 |
| Mixed wording | 29 | 29 | 5 | 9 |

The perfect count is on the wording family seen in mixed training. New
wording still causes both edits to fail the composed behavior check most of
the time. These are development diagnostics derived from generated OCI
source, not held-out field or repository edits. For exact literal forms
neither model is needed. The subset is shared with the single-edit
development bench, not an independent second source of evidence.

Reproduce after building the single-edit caches and semantic-mix runs:
`python -m compound_edits.prepare`, `bash compound_edits/run.sh stencil`,
`bash compound_edits/run.sh rotary`, `python -m compound_edits.compare`.
[Plan](PLAN.md) · [Numeric summary and compile counts](validation.json)
