# Training-only docstring auxiliary set

This is **not another test set**. It is an optional, small sample of naturally
written English docstrings and corresponding Python functions. The broad sample
mostly lies outside the bounded evaluator's language.

## Reproduce

From the experiment directory with Python 3.12:

```sh
python -m benchmark.generate
python -m benchmark.rich
python -m benchmark.human_style
python -m benchmark.natural
python -m benchmark.natural --offline
python -m unittest benchmark.test_natural
```

The first three commands generate references for overlap checks. The networked
step retrieves only named educational modules, verifies pinned Git blob hashes,
and saves them and the MIT notice under `benchmark/cache/natural/`. It also
forms one-way exclusion fingerprints from the checksum-verified public
HumanEval archive, without emitting public training examples. The offline step
rechecks the local source files and regenerates the data. Keep **all** caches,
source files, corpora and model files out of version control.

Source: [TheAlgorithms/Python at 9059f70](https://github.com/TheAlgorithms/Python/tree/9059f70e80e3be3c987b9e7c20d63f5053b0d440),
[MIT license](https://github.com/TheAlgorithms/Python/blob/9059f70e80e3be3c987b9e7c20d63f5053b0d440/LICENSE.md),
copyright 2016–2022 TheAlgorithms and contributors. The full license is retained
alongside the local outputs. Preserve the notice with any copies.

## Contents and caveats

- `train.jsonl`: 97 training rows from 81 of 207 explicitly selected files.
  62 math, 22 string, 8 conversion, 4 dynamic programming, 1 sorting.
- `checked.jsonl`: **subset** of the above, not additional data. All 8 rows
  pass all their 34 literal doctests using the bounded interpreter; each has
  at least two checks. This is not a full upstream test run.
- 89 other rows have no functional verification: 78 use unsupported syntax,
  2 are rejected at evaluation, and 9 have no eligible direct literal examples.
  The broader sample is an optional language-model auxiliary signal only.
- `manifest.json` contains extraction counts and hashes. The broad set SHA-256
  is `2cae8b019bf4372bddca0c07bc77a7ebb271961c180036e7797ba6a0da706198`;
  checked subset SHA-256 is `0cb1b7c146f6729b636ac56d1bf7ea85ff75216a5271a191461efeccdbba1741`.

No fetched Python is imported or natively executed. Extraction reads syntax
trees, uses an English-prose heuristic on docstrings, removes type hints and the
docstring, and renames the entry point to `solve`. It keeps the algorithm,
including exception guards. Static filters exclude unsupported dependencies,
long implementations, known contest references and duplicate bodies or prompts;
at most four examples come from a file. Eligible doctests are direct literal
calls only, parsed without a doctest runner. Nonempty examples with mismatching
or runtime-failing results are excluded.

Holdout references are used only for one-way hashes. The check compares
normalized prompts and AST bodies, ignoring formatting, function signatures and
local variable names, against all 164 public HumanEval references, the 24-item
utility audit and 1,536 pipeline/control-flow validation and test rows. No exact
fingerprint collision was found. This is not protection against paraphrases,
equivalent algorithms, related topics, or every kind of benchmark contamination.
Use only prompt and code as supervision. Do not select or assess from holdouts.
