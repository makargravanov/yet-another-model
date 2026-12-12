# Exact CPU resume for remaining paired experiments

Two executor interruptions ended several early training processes, before
the actual experiments completed. Old partial directories are archived
locally, never counted in final model comparisons. The fixed recipes
restart from scratch once, with exact recovery enabled.

The training cursor stores model, optimizer and CPU random state, step,
counts, best validation loss and timings, plus training/vocabulary/data
digests and an engine source fingerprint. Writes are atomic and separate
from the inference checkpoint. Recovery reconstructs the deterministic
batch/perturbation stream from the seed and skips already completed batches
without repeating optimizer updates or re-using a different step schedule.
Logged steps beyond the last recoverable boundary are rolled back.
This covers paired single-phase, random-init CPU training only.

The resumable campaign locks each run directory across its subprocesses.
After reattaching, run the same command, not different training arguments
against an existing recipe. Completed generation/evaluation folds are not
re-run. The state's source and all local weights remain excluded from
GitHub; only code and checksummed output summaries belong there.

```bash
python -B -m unittest -q architecture.test_recovery
python -B -m broad_mix.campaign --jobs 6 retrieval coverage lr copy
```

The test checks uninterrupted vs paused/continued training with nonzero
dropout and source perturbation. Model tensors, Adam state, step counts,
CPU RNG, validation loss and sample/token counts are equal.
