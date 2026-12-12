# Practical function audit, work-v1

A sealed **evaluation-only** set of 40 practical English-to-Python requests.
Authored by an assistant for this experiment, not collected from users,
a published benchmark, or an independently sampled workload. Authoring
and membership were fixed without examining candidate model outputs.
Never use these rows to fit a vocabulary, train, choose checkpoints,
tune prompts, or select architectures or decoding settings. This applies
to the source fixtures as well as local JSONL files.

## Protocol

- 10 tasks each: billing, text fields, tabular records, timelines.
  All requests include a public callable signature. Each task has 8–10
  distinct literal probes, 332 total. Outputs were specified as literals,
  never produced by executing the reference solution.
- 32 singletons and four labeled two-task groups. In each pair, the
  signature and probe inputs are identical but one requirement changes.
  The two references disagree on 4–6 inputs per pair. Swapping them
  must fail each pair on exactly those inputs. The 40 tasks are **not**
  40 independent observations; keep the 36 groups intact when resampling.
- Generate one complete, unmodified function using only the opaque ID and
  prompt. Primary score: tasks passing every probe out of 40. Secondary:
  pairs with both variants passing out of four. Keep failed, missing and
  unsupported outputs in the denominator. The existing bounded interpreter
  checks exact values and types; unsupported Python features may be
  valid elsewhere. Finite probes cannot prove semantic correctness.
- The offline seal rejects normalized prompt and function-body collisions
  against prior references, including all 974 MBPP records, all 2,849
  OCI lineage rows and the earlier 24 utilities. The check normalizes
  words in descriptions and renames local identifiers in parsed bodies;
  it cannot rule out semantic overlap.

## Reproduce

Run from the experiment root on Python 3.12:

```sh
python -m unittest -v fresh_eval.test_audit
python -m fresh_eval
```

Source-only tests pin prompt and task bytes and replay all references
without downloading anything. The full seal requires the earlier local
[MBPP](../benchmark/MBPP.md) and [OCI extension](../benchmark/OCI_EXTENDED.md)
reference caches, including prior one-way overlap fingerprints. Missing
prerequisites fail closed. No task, probe or model code runs natively.

`frozen.json` contains the fixed checksums and group statistics. Local
`cache/prompts.jsonl` contains no reference code, cases or group labels;
use only this file for generation. Keep `cache/tasks.jsonl` for the
bounded scorer. Do not commit generated files or predictions.
