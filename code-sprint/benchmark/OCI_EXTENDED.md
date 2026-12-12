# Additional verified training rows, frozen broad128 holdout

This scaling experiment uses **generated** OpenCodeInstruct descriptions,
solutions and examples. It does not claim independent correctness. The
extension uses [NVIDIA, Ahmad et al. (2025), CC BY 4.0](https://huggingface.co/datasets/nvidia/OpenCodeInstruct/blob/8f3ba5bafe4d6e8db46082cf7ae6741bc370604d/README.md)
and [Google Research MBPP](MBPP.md) in the paired arms only. Both are
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original
attributions, input licenses and transformation notes remain in the
local caches. Keep all caches, corpora and model artifacts untracked.

## Reproduce

Run the pinned [original OCI pipeline](OCI.md) with its prerequisite datasets
first. Keep `duckdb==1.4.4` in the same isolated environment. Reuse an existing
frozen broad split if available; otherwise create it once:

```sh
python -m broad_mix.prepare --broad benchmark/cache/oci/checked.jsonl
python -m benchmark.oci_extend
python -m benchmark.oci_extend_audit --seal
python -m unittest -v benchmark.test_oci_extend
```

The loader reads only the pinned training shards 3–10 from the same
revision (968,895,214 bytes in total) following original shards 0–2.
For an offline run put the pinned Parquet files under a fresh
`--cache PATH`, use `--offline`, then give the audit the same path.
Neither loader nor audit runs solution, assertion or generated Python
natively. Only the original bounded interpreter is used. Python 3.12
rendering and group hashes are part of the frozen configuration.

## Roles and exclusions

The original 128-task development holdout is fixed. It has 128 fine
keys, which retain operator identities and variable-reuse relations,
and 126 coarser skeletons ignoring those details. Normalized prompts,
specifications, source prompt hashes, function bodies, IDs and both
group keys are blocked. The previous training arm shared zero fine
keys, but 75 OCI rows and three MBPP train rows shared coarse skeletons
with development. **Compare against the new smaller control**, not the
old unfiltered run. The same code can still have semantic near-duplicates;
skeleton-disjointness is not a guarantee of unseen algorithms.

The extension processes shards in order and each shard in physical row
order. It retains the original admission, supported syntax, literal tests
and deduplication policies, starting with the entire 1,233-row release as
already seen. All prior one-way reference exclusions remain active.
After those checks, also exclude broad128 overlaps and any task flagged
by the original post-extraction topic screen. No evaluation predictions
are inputs to selection. Candidate counts by rejection and shard, source
sizes and pins, and artifact digests live in the local manifest.

## Local outputs under `benchmark/cache/oci_extended/`

- **original-filtered.jsonl**: smaller training arm, 1,030 OCI + 61 MBPP
  tasks, 10,483 checks. SHA-256:
  `40f349b5b1a212f180cadc5e550715a5b5e932adb8ae9b00b438e8e7ef4eec1c`.
- **broad-filtered.jsonl**: identical 1,091-row prefix plus 1,616 extra
  OCI tasks, 2,707 tasks total and 26,643 checks. SHA-256:
  `ba5f26861af6592075e8137a5d9ca25e18b8561ed68b5a972b9a6be6e1da18ed`.
- **extra.jsonl**: the 1,616 supplemental training rows alone. All
  16,160 literal examples pass the same bounded interpreter. Eight tasks
  have one distinct expected answer and 14 have repeated inputs. Neither
  guard consistency nor topic filters guarantee faithful prose.
- **train.jsonl**: OCI only, 2,646 training rows without the MBPP portion.
- **checked.jsonl**: lineage only. **Never use for training or vocabulary.**
  Its first 1,233 rows are byte-identical to the complete OCI release
  including the 128 held-out tasks. It appends all 1,616 extra rows.

Out of 329,455 preselected candidates, 1,616 retained. By shard:
262, 221, 195, 161, 179, 192, 131, 275. Deduplication blocked 12,690
within-source repeats and 1,619 earlier-source matches. Another 54
candidates shared coarse skeletons with broad128. There are 1,468
distinct coarse groups among the additions; 1,288 are new relative to
the smaller OCI training slice. The median OCI target grows from 128.5
characters in the retained original slice to 137 in the added slice.
All checks passed with zero direct, prompt, normalized body, fine-group
or coarse-group overlap against broad128 in the two paired training sets.

`READY` is written atomically **only after** the final audit verifies
all digests, prefix identities, metadata, holdout exclusions and every
paired training reference. Its single line is the row count followed
by the SHA-256 for **broad-filtered.jsonl**, not checked.jsonl.
Use the same tokenizer and optimizer/update budget across matched arms.
At fixed update count, more distinct tasks also mean fewer repeats per
task, so the comparison measures a diversity/repetition tradeoff.
