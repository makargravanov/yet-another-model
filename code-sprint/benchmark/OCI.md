# OpenCodeInstruct: generated utility-training slice

This supplement is **model-generated**, not human-written code. English
specifications, Python targets and assertions come from the same training
dataset. Passing the probes means consistency with those probes, not a proof
that the code meets the prose. An internal holdout is useful for transfer
within this source; report human-written external tasks separately.

Source: NVIDIA Corporation (2025), Ahmad et al.,
[OpenCodeInstruct dataset card and license](https://huggingface.co/datasets/nvidia/OpenCodeInstruct/blob/8f3ba5bafe4d6e8db46082cf7ae6741bc370604d/README.md).
[Training shards](https://huggingface.co/datasets/nvidia/OpenCodeInstruct/tree/8f3ba5bafe4d6e8db46082cf7ae6741bc370604d/data)
0–2 only, 366.4 MB combined. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The loader records the source, license and modifications alongside local
outputs. Preserve those notices with copies. No source corpora, extracted
examples, predictions, caches or model weights in the repository.

## Reproduce

From the experiment directory with Python 3.12, first follow [MBPP.md](MBPP.md)
to create the exclusion sets and local license notice. Install the one
preprocessing dependency in an isolated environment, then run:

```sh
python -m pip install --only-binary=:all: duckdb==1.4.4
python -m benchmark.oci
python -m benchmark.oci_audit --seal
python -m unittest -v benchmark.test_oci
```

The loader reads only pinned Parquet files using a single-threaded local
query. No source scripts, examples or model predictions are natively
executed. The bounded interpreter handles each extracted reference.
Use `python -m benchmark.oci --offline` if the three Parquet files and the
source card already exist locally. Once sealed, the directory is frozen;
to rebuild use a fresh `--cache PATH` for both commands. The audit checks
the pinned digests, all probes and group keys before atomically writing
`READY` with the row count and SHA-256. No download is needed for the audit.

## Selection

- Iterate by shard then zero-based Parquet row number; no model ranking,
  random sampling or task augmentation. Require upstream pass fraction
  1, a function definition and bounded question, answer and test lengths.
  This first pass selected 123,108 candidates from three shards.
- Restrict to short English utility descriptions and omit out-of-scope
  topics. Require a single Python code fence containing just one standalone
  function, one to five positional arguments and a return statement. Exclude
  helpers, imports, additional executable examples and dependencies.
- The model sees a signature and the first English specification paragraph
  of the function docstring, not the original long question, test examples
  or a rationale. Use `solve` as entry point, drop the docstring from the
  target and standardize layout with `ast.unparse`. No rewriting algorithms.
- Require every listed assertion (3–32; all retained tasks have exactly 10)
  to be a direct call with positional literal inputs and literal expected
  value or direct boolean check. Require at least three distinct inputs and
  all upstream statuses to be pass. Independently parse and replay every
  test using the ordinary guard with strict type equality.
- Exclude normalized prompt or program matches against prior synthetic
  suites, 24 original utility tasks, all 164 public reference fingerprints,
  31 checked natural functions and all 974 MBPP records, including rows
  unused for scoring. Block literal-insensitive body shapes against MBPP as
  well. Keep the first representative of each program shape, source prompt,
  specification and source ID. This removed 565 earlier-source matches and
  4,267 within-source repeats after verification. No guarantee of semantic
  uniqueness or absence of all paraphrases.

## Artifacts and groups

Under `benchmark/cache/oci/`, `checked.jsonl` contains 1,233 tasks, 12,330
checks, 1,008 structural groups, max group size 7. Contributions by shard:
579, 363, 291. Only six tasks have a single distinct expected value; seven
have nine distinct inputs instead of ten. Full SHA-256:
`97adee43c55a013e1af5318e99c9271577c5297d462e02532f34e599dcf27a8e`.
`checked-256.jsonl`, `checked-512.jsonl`, `checked-1024.jsonl` are exact
prefixes, **not additional training tasks**. The manifest includes all hashes
and first-exclusion counts.

- `source_prompt_sha256` and `spec_sha256`: normalized original question
  and extracted English specification, respectively.
- `body_shape_sha256`: function-body AST ignoring layout, docstrings,
  local names and literal values, retaining literal types and operators.
- `group_sha256`: coarser AST skeleton, ordered node types with operators
  merged. Split **before fitting the vocabulary**, withholding entire
  groups across every experimental arm when using an internal validation
  set. Membership in an earlier prefix does not override this rule.
- `control_flow`: explicit loop with branch 327, loop alone 45, branch
  without explicit loop 415, comprehension without either 232, straight
  214. `family` includes the `oci_` prefix. These fields are metadata for
  splitting or reporting, not model inputs.
