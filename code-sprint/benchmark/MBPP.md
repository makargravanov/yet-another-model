# MBPP: a filtered natural-language programming slice

Purpose: fit on small, independently written English-to-Python tasks, and
measure a fixed, compatible held-out slice. This is **not the official MBPP
score**. Neither upstream Python nor generated candidate Python is run natively.

## Provenance and license

Austin et al., *Program Synthesis with Large Language Models* (2021).
Google Research's [original MBPP and split definitions](https://github.com/google-research/google-research/tree/4f8b1d34ffe4f6440b4ed5a14af16b22699e8546/mbpp),
not the smaller hand-edited release. The [Google Research dataset card](https://huggingface.co/datasets/google-research-datasets/mbpp/blob/4bb6404fdc6cacfda99d4ac4205087b89d32030c/README.md)
marks the dataset [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The loader records attribution, transformations, the original text, both
notices (dataset and separate repository license), and checksums locally.
Retain attribution and notices with any later copies. Never commit the
cache, source corpus, generated data, predictions or weights.

## Reproduce

From the experiment directory, Python 3.12:

```sh
# Generate the datasets needed for one-way fingerprint exclusions, if absent.
python -m benchmark.generate
python -m benchmark.rich
python -m benchmark.human_style
python -m benchmark.natural
python -m benchmark.exercism
# Fetch and verify all pinned source files once.
python -m benchmark.mbpp
# Verify/rebuild from the local cache only.
python -m benchmark.mbpp --offline
python -m unittest -v benchmark.test_mbpp
```

Files live in `benchmark/cache/mbpp/`. Use **only train.jsonl** for exposure,
augmentation or vocabulary fitting. Use val.jsonl for development and keep
test.jsonl sealed until choosing the final settings. The local manifest has
the complete selected ID lists, partition checksums and first exclusion
reason counts. Unit tests pin the exact three JSONL files and replay every
reference in the bounded interpreter if the cache exists.

| Official roles (IDs inclusive) | Original | Retained | Primary cases |
| --- | ---: | ---: | ---: |
| Few-shot (1–10), excluded | 10 | 0 | 0 |
| Test (11–510) | 500 | 113 | 339 |
| Validation (511–600) | 90 | 16 | 48 |
| Train (601–974) | 374 | 64 | 192 |

## Admission rules, independent of model predictions

1. Preserve official roles. Require a small standalone function, no setup,
   no module helpers or top-level imports. Skip out-of-scope topics. Reject
   references where renaming may change lookups. Rename the entry to
   `solve`, remove docstrings, render with `ast.unparse`. No rewriting
   unsupported algorithms. The model sees only the signature and original
   task description, not examples, cases or upstream code.
2. Require all three primary assertions to call the same function on
   distinct positional inputs. Only tiny, JSON-preserving literals, exact
   equality, boolean assertions and identity with booleans/None qualify.
   No helper calls or reconstructed outputs. All three must pass the
   ordinary `benchmark.evaluate` guard with strict type equality, even for
   booleans and numeric types. The optional 16 challenge assertions in
   the original test split are not used in any partition.
3. Block normalized prompt/body hits against prior reference sets: 164
   HumanEval, 24 independent utilities, both synthetic suites, and the 31
   checked natural auxiliaries. No model outputs participate. Also block
   raw earlier MBPP partitions in the order few-shot → test → validation
   → train, even if those earlier rows are themselves ineligible. Within
   each partition keep the first eligible representative by task ID.
   Prompt keys are lowercase alphanumeric word sequences; body keys use
   parsed function bodies with docstrings and layout removed and local
   identifiers normalized. This does **not** prevent semantic near-duplicates.
4. Of 374 train rows, 102 were nonstandalone, 109 were unsupported by
   the interpreter, 61 lacked direct literal assertions, 20 had potential
   name dependencies, 9 matched an earlier reference, 6 failed or were
   rejected during interpretation, 1 had extra setup, 1 duplicated a
   train row and 1 was out of scope. That leaves 64 tasks.

The slice favors short, simple functions; it omits many ordinary Python
features. Three checks do not prove general correctness. The 16-task
development partition is too small to rank close models confidently.
Report the split, numerator, denominator and guard policy with any scores.
