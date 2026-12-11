# Small checked Exercism training supplement

This is a **training-only** source of short English descriptions and standalone
Python functions. It is not a test of generalization to Exercism. Do not mix
these exercises into an Exercism evaluation.

Run these commands from the experiment directory with Python 3.12:

```sh
python -m benchmark.generate
python -m benchmark.rich
python -m benchmark.human_style
python -m benchmark.exercism
python -m benchmark.exercism --offline
python -m unittest benchmark.test_exercism
```

The first three commands generate the local exclusion sets. The fourth fetches
19 allowlisted, checksum-pinned files, plus the public reference archive for
one-way exclusion hashes. The fifth re-verifies the cache without network access.
No upstream code or tests are imported or natively executed. The source verifier
reads the Python AST, removes the docstring, renames the entry to `solve` and
leaves the body unchanged. The ordinary bounded interpreter must pass every
selected case. Practice tests are restricted to direct literal assertions;
concept tests use independently authored literal fixtures, supplemented by
direct literal doctest examples where present. These are **not** full upstream
test runs.

The output `benchmark/cache/exercism/checked.jsonl` contains 23 functions from
11 exercises. Of 27 manually selected candidates, three disagreed with examples
and one had a holdout fingerprint match. All 23 retained references pass
129 checks (minimum 4 each): 41 upstream literal assertions, 8 literal doctests
and 80 local checks. The output SHA-256 is
`67d1592342917b2dc2dc40460157cb631a832fe7138e6c7c1214c2ab5f72c767`.

Descriptions are short upstream docstring summaries or practice instructions,
with explicit clarifications for some underspecified details. The set is small,
mostly simple operations and skewed toward the guard's syntax. Normalized
prompt/body hashes exclude repeats against the 164 public reference solutions,
24 utility tasks and 1,536 synthetic validation/test tasks. This does not establish
semantic novelty. The 23 normalized bodies and IDs also differ from the 8
checked rows in the previous optional TheAlgorithms set.

## Source and notices

- [Exercism Python](https://github.com/exercism/python/tree/9853d10002896b26706defefb24407b8386afcda),
  [MIT, copyright 2021 Exercism](https://github.com/exercism/python/blob/9853d10002896b26706defefb24407b8386afcda/LICENSE).
- The practice assertions reference [Exercism problem specifications](https://github.com/exercism/problem-specifications/tree/81954f93026566a011560c8ae3a9a58f18c6b0fd);
  [MIT notice, copyright 2014, 2019, 2021 Exercism](https://github.com/exercism/problem-specifications/blob/81954f93026566a011560c8ae3a9a58f18c6b0fd/LICENSE).
  Actual assertion data come from the pinned Python source, not a reconstruction
  of historical problem-specification revisions.

The complete notices are saved as `LICENSE` and `LICENSE.problem-specifications`
next to the local output. Preserve those notices with copies. Keep generated
corpora, upstream source files, caches and checkpoints out of version control.
