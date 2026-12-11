# English → Python functional tests

Two reproducible synthetic benchmarks, not a measure of general software engineering.
The model sees only the English prompt at inference and must emit the **entire**
function. No template completion, best-of-N selection or execution-based repair
is part of this score. Prediction rows are `{"id": "...", "code": "..."}`.

Run from the parent directory (Python 3.12; standard library only):

```sh
python -m benchmark.generate
python -m benchmark.rich
python -m unittest benchmark.test_benchmark
python -m benchmark.audit
python -m benchmark.rich.audit
python -m benchmark.evaluate benchmark/data/val.jsonl predictions.jsonl --out metrics.json --details details.jsonl
python -m benchmark.audit --split val --predictions predictions.jsonl
python -m benchmark.rich.audit --split val --predictions rich-predictions.jsonl
```

The two generators write `benchmark/data/` and `benchmark/rich/data/` locally,
including SHA-256 manifests, train/val/test JSONL and all probe cases. Do not feed
cases, challenge labels, family names, or validation/test answers to a model.
Select on **validation** and freeze models before using the test split;
the split is held out by protocol, not a secret server-side test set.
A changed training size or seed regenerates *all* splits. Never combine runs on
different generated datasets without checking their hashes and separation.

## Pipeline (`pipeline-v1`)

- 4,096 train, 384 validation, 384 test; half scalar and half integer lists.
  Training has 2–4 sequential transformations; final return is the result,
  or on lists optionally the total or count. The oracle uses trusted functions
  independent of the text interpreter. A task passes only on **all** 31 integer
  or 14 list probes.
- Split is at operation-skeleton level including the return action, ignoring
  numeric arguments. The train, validation and test splits contain 1,854, 330
  and 318 distinct skeletons with no overlap. Observed result vectors, prompts
  and IDs are also disjoint. Constant results, identity functions, and steps
  with no effect on any probe are rejected.
- Each eval split has 96 tasks in each challenge: `composition` with a directed
  transition absent from the other splits; `wording` with a different wrapper
  and phrasing bank; `literal` with one new numeral (10–14 val, 15–19 test);
  `depth` with 5–6 operations. The wording bank is shared by val and test, not
  train. All four challenges use held-out skeletons, so do not ascribe a difference
  exclusively to wording or numbers.
- Controls across 4,864 rows: all references pass; rotating reference programs
  within each family passes zero, and dropping the first transform passes zero.

## Control flow (`control-flow-v1`)

- 4,608 train, 384 validation, 384 test. Three equal families: two integer inputs
  with an `if/else` expression choice (`piecewise`), a filtered accumulation loop
  (`filtered_sum`), and the first or last qualifying element transformed with an
  early return and fallback (`find`). 86 scalar pairs or 31 list probes per task.
  List oracles use selection/filtering and reductions instead of running loops
  from the generated answer.
- The partition unit is a predicate–value operation pair **without constants**.
  Both branches of a scalar task must use pairs in that split. The two list
  families share the same held-out pairs. The independent audit reads the
  canonical reference AST and finds 150/68/69 distinct pairs in train/val/test
  with no crossing. Exact result vectors, prompts and IDs do not repeat.
- Half of each eval family uses train-style English for new pairings; the other
  half also reorders the instructions (`pairing+wording`), with different
  wrappers in val and test. Both still use the same primitive vocabulary.
- Controls across 5,376 tasks: all canonical references pass; replacing the
  condition with `True` passes zero.

## Scoring and limits

`benchmark.evaluate` scores the first and only prediction per task, without
extracting Markdown or changing indentation. Missing predictions count as
failures. Unexpected or duplicate IDs are errors. `pass_at_1` is the proportion
passing every case; exact match ignores trailing whitespace. `syntax_rate`
means accepted by the AST parser (including parseable but unsupported programs);
`supported_rate` means the static subset check passed. A runtime rejection,
limit, exception or mismatched answer still counts as a failure. The
`n_passed` counter is partial if evaluation stops at a runtime error.

The interpreter handles only a small bounded Python subset: simple assignments,
branches, bounded for-loops and single-generator list comprehensions, basic
arithmetic and comparison, indexing/slicing, selected builtins, and read-only
string/list methods. Calls dispatch through explicit allowlists. No arbitrary
attributes, imports, callbacks, decorators, recursion, mutation of containers,
or native execution of generated code. Per candidate: at most 2,048 source
characters and 160 AST nodes; per call: 3,000 interpreter steps, bounded numeric
and container sizes. Results must match in type as well as value. This is a
language subset, **not** a general Python runtime or a system sandbox. Some valid
Python solutions are intentionally unscored as unsupported and count as failures.

The optional stress command adds 32 deterministic probes per row (default seed
918273), independently reconstructed from known canonical operations. It reports
both ordinary and augmented results; it never replaces the fixed score. Finite
tests are not proofs of equivalence or semantic uniqueness. The data are
procedural and templated; solving them does not imply transfer to public
benchmarks, unfamiliar APIs, debugging, or long programs.
