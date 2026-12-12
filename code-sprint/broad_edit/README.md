# Matched single edits with full-function output

Given an existing Python function and one English change request, regenerate
the function without a patch action or post-processing. Both seed pairs
match 3,029 training edits, 136 development edits (85 source functions),
vocabulary, architecture width 112, seed within pair, 1,800 updates,
and processed tokens. Functions are generated OCI references, not source
from real repositories. The three prompt columns are views of **the same
136 edits**, evaluated with independent behavioral probes.

| Method/seed | Literal | Reworded literal | Semantic wording | Train CPU s |
|---|---:|---:|---:|---:|
| Stencil 17, 476,874 parameters | 126 | 86 | 5 | 202.59 |
| RoPE 17, 476,808 parameters | 131 | 122 | 27 | 349.27 |
| Stencil 83 | 122 | 102 | 7 | 215.39 |
| RoPE 83 | 130 | 132 | 26 | 310.10 |

Copying the source unchanged passes none. A regex for the exact literal
grammar plus a unique-token replacement already scores 136 on each of
the first two columns, no model needed. That baseline is deliberately
not a parser for the semantic syntax. Some non-exact functions can also pass
the test inputs; see AST-match and per-family counts in the JSON summaries.
At 1,800 updates and one CPU thread (batch 24), Stencil decodes the
literal fold in 1.13–1.29 s vs 2.44–2.98 s for RoPE. The quality ranking
**reverses** relative to the compact action model on reworded explicit
requests, even though Stencil still uses less CPU.

After preparing the pinned OCI caches (see [broad English coding setup](../broad_mix/PRIMARY-17.md)):

```bash
python -m broad_edit.prepare
PYTHON_BIN=python bash broad_edit/train.sh 17
python -m broad_edit.score --seed 17
# Repeat with seed 83.
```

[Seed 17 aggregate](validation-17.json) · [Seed 83 aggregate](validation-83.json)
· [Compact output comparison](../broad_edit_action/RESULTS.md)
