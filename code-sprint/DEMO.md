# Try a local patch suggestion

This demo is a bounded **one-token edit** learner, not an unrestricted code
assistant. It proposes a diff and never changes the file or executes code.
Python 3.12 and PyTorch CPU 2.8 were used in the experiments. Run from
`code-sprint/`; commands with `bash` assume a Linux environment or WSL.

First reconstruct the [pinned OCI training caches](benchmark/OCI_EXTENDED.md)
and [grouped English validation split](broad_mix/PROTOCOL.md).
Then make and train the small action corpus:

```bash
python -m broad_edit.prepare
python -m broad_edit_action.actions train \
  --tasks broad_edit/cache/train.jsonl --out broad_edit_action/cache/train.jsonl
python -m broad_edit_action.actions semantic \
  --tasks broad_edit/cache/val.jsonl --out broad_edit_action/cache/semantic.jsonl
python -m broad_edit_action.semantic_mix
PYTHON_BIN=python bash broad_edit_action/run.sh stencil 17
PYTHON_BIN=python bash broad_edit_action/mix_run.sh stencil 17
```

With a local `example.py`:

```python
def solve(values):
    return [number for number in values if number >= 0]
```

Ask for a patch:

```bash
python -m broad_edit_action.suggest \
  --checkpoint broad_edit_action/runs/stencil-semantic-mix-17/last.pt \
  --source example.py --request 'Make the >= comparison strict'
```

The measured checkpoint suggested `PATCH >= TO >`; the diff removed
the zero entries from the filter result without rewriting other code.
The tool always treats its suggestion as unverified. It can select a
different legal edit if it misreads the request. The source must use the
lab's small Python grammar and have a unique token site; do not use
this as a general Python editor. [Audit and limits](edit_transfer/RESULTS.md)

## Short offline run: generate a Python pipeline

The matched pipeline study needs no downloaded dataset. The examples and
behavioral tests are generated locally. Install PyTorch once; then:

```bash
python -m benchmark.generate
python -m pipeline_dsl.prepare
PYTHON_BIN=python bash pipeline_dsl/run.sh stencil python 17
python -m architecture.generate \
  --checkpoint pipeline_dsl/runs/stencil-python-17/last.pt \
  --input benchmark/data/val.jsonl --output pipeline_dsl/cache/predictions.jsonl
python -m benchmark.evaluate \
  benchmark/data/val.jsonl pipeline_dsl/cache/predictions.jsonl
```

This is the roughly 0.53M-parameter setting, about 96–97 CPU seconds of
training on the tested machine. In a clean source snapshot this exact recipe
reproduced 283/384 on the guarded validation slice. It practices explicit combinations of
known transformations, not general Python tasks; see [held-out results](pipeline_dsl/RESULTS.md).
