# A 275k-parameter function selector, not a code generator

A learned scorer chose better **existing** answers on a small in-domain
validation set. It did **not** solve any additional tasks on the external
MBPP development slice. None of these scores measure synthesis of new
code. This experiment used development tasks only.

## One choice, then a guarded check

Each query provides an English task with the requested positional
signature. All methods use the same fixed index of 2,707 training
functions ([2,646 OpenCodeInstruct + 61 MBPP](../benchmark/OCI_EXTENDED.md)).
Find the nearest examples of matching arity by 0.65 × word cosine +
0.35 × character trigram cosine, both TF-IDF. The result is a **single
training function copied verbatim**, including parameter names. No
examples, cases, feedback or reference solutions for a new query enter
its ranking; there are no retries or program edits.

The [original plan](PLAN.md) froze seed 17 and calibrated top-10 as the
primary result. [Two follow-ups](REPEAT.md) changed only the initialization
and dropout seed. The same 128 OCI and 16 MBPP development tasks are reused;
these are not three independent data samples. Counts below are tasks passing
all available finite checks in the [bounded interpreter](../benchmark/evaluate.py).
See [aggregate results and fingerprints](validation.json).

| Method | Broad /128, seeds 17 / 83 / 137 | MBPP dev /16, all seeds |
|---|---:|---:|
| Unchanged TF-IDF, first match | 45 / 45 / 45 | 2 |
| 18 hand-engineered features only, top 10 | 44 / 44 / 44 | 2 |
| Learned prompt-code cosine alone, top 10 | 48 / 49 / 51 | 2 |
| **Calibrated cosine + features, top 10** | **53 / 51 / 50** | **2** |
| Hand-engineered only, top 5 | 44 / 44 / 44 | 2 |
| Learned cosine alone, top 5 | 53 / 50 / 52 | 2 |
| Calibrated, top 5 | 53 / 51 / 51 | 2 |
| Diagnostic: any pass in first 5 / first 10 | 62 / 67 | 3 / 3 |

The last row uses answers to determine whether any candidate would work,
**not** to select one; it is not deployable. Even perfect top-10 selection
could not solve 61/128 broad and 13/16 MBPP tasks using this pool.

| Primary top 10: broad | Choices changed | Gained vs TF-IDF | Lost | Both pass | Pass + exact parameter names |
|---|---:|---:|---:|---:|---:|
| 17 | 48 | 9 | 1 | 44 | 38 |
| 83 | 50 | 8 | 2 | 43 | 36 |
| 137 | 51 | 8 | 3 | 42 | 36 |

Mean broad success rose from 35.2% to 40.1% (+4.95 percentage points).
All three seeds agreed on 98/128 selected IDs, seven recovered tasks and
one regression. They passed exactly the same two MBPP tasks as TF-IDF.
The guard calls functions positionally; also requiring exact public
parameter names leaves 32 broad and zero MBPP for TF-IDF vs 38/36/36
broad and one MBPP per seed for the ranker.

Concrete changes, identical across seeds (examples paraphrased from
[NVIDIA OpenCodeInstruct](../benchmark/OCI_EXTENDED.md), CC BY 4.0):

- **Gain** (OCI ID prefix `55a6c47b`): third-smallest element of
  `[7,10,4,3,20,15]`. The nearest match presumes a sorted array and
  returns **4**. The second match sorts before indexing and returns **7**.
- **Loss** (`04daaa2a`): sort names. Both candidates sort nonempty lists,
  but on `[]` the newly preferred second match returns a message instead
  of the expected empty list.

No overlapping IDs, normalized descriptions or alpha-normalized reference
bodies were found for either slice. The strict input pool also excludes
the broad validation set’s fine and coarse code skeletons. **Equivalent
algorithms with different implementations can still appear**, as above.
The broad holdout has largely generated English and many small common
operations. Better selection on that distribution does not establish
generalization to human requests or an advantage in writing Python.

## Learning and costs

1. [Train-only mining](mine.py): each function passes its own cases.
   Score the first ten *other* same-arity functions on that training
   task’s cases. Across 27,046 cross-pairs: 4,156 finite-case positives;
   16,512 wrong answers and 4,407 runtime failures used as negatives.
   Ignore 1,960 rejections and 11 interpreter limits. No native candidate
   execution. 2,661 queries have eligible negatives.
2. [Two towers](model.py): weighted bags of prompt terms/trigrams and
   [AST nodes/edges](features.py) with local names removed, argument
   positions retained. Optimize normalized 48d cosine, 15% feature
   dropout, 60 AdamW updates (lr 0.02), uniform weight per eligible query.
   Compare each positive (including self) to each negative using
   `softplus(1 + 8 × (negative − positive))`.
3. [Calibration](train.py): four train-ID folds exclude each calibration
   query’s labels from its encoder fit. Candidate code and vocabulary are
   shared within training. No self matches in calibration: they would
   win by exact text. 1,219 queries have both positive and negative
   **other** candidates. Fit a ridge-regularized pairwise logistic
   score on out-of-fold cosine + 18 hand-engineered features (including
   lexical overlap, argument names, literals, API names and code length).
   Refit the encoder once on all eligible train queries per seed.
4. [Inference](selector.py): 48 × (4,800 + 931) + 19 = **275,107** primary
   parameters. The separate hand-engineered-only control has 18 weights.
   This count excludes nonparametric storage: 787,690 UTF-8 bytes of
   training text and code alone, plus TF-IDF index, features and cached
   vectors. Do not compare this as a standalone 275k generative network.

CPU seconds, one PyTorch thread: mining 39.06 once, then 11.16 / 11.83 /
11.50 per seed including calibration. Seed 17 cold load and index build
0.675 s. Warm mean CPU time per broad query 11.13 ms search + 0.93 ms
reranking (12.06 ms total); MBPP 8.91 + 0.77 = 9.68 ms. These timings
include control scoring but not interpreter checks, JSON I/O or startup.
Host contention makes them indicative, not a latency guarantee.

## Reproduce

From the experiment directory, Python 3.12 and PyTorch 2.8 CPU. Prepare
the [pinned corpus and strict split](../benchmark/OCI_EXTENDED.md) and
[MBPP development](../benchmark/MBPP.md) first. Use the exact files
`benchmark/cache/oci_extended/broad-filtered.jsonl`,
`broad_mix/cache/broad-val.jsonl` and `benchmark/cache/mbpp/val.jsonl`.
The scorer also checks both pinned [baseline](../broad_mix/RETRIEVAL.md)
summaries in `broad_mix/broad-filtered-{broad,mbpp}-retrieval.json` and
the **exact** top ten IDs, order and TF-IDF scores on every request.
No new split is selected. Cases are inspected only during guarded label
mining (train) and after prediction freezing (development).

```sh
export OMP_NUM_THREADS=1
python -B -m unittest -v retrieval_rank.test_rank  # offline, no corpus
python -B -m retrieval_rank.mine
python -B -m retrieval_rank.train
python -B -m retrieval_rank.dev
python -B -m retrieval_rank.score
python -B -m retrieval_rank.repeat
python -B -m retrieval_rank.summarize > retrieval_rank/runs/summary.json
```

Inference requires only the strict training file and a locally trained
checkpoint. Use the seed-17 default. The following consumes JSONL with
**exactly** `id` and `prompt` and emits `id`, `code`:

```sh
python -B -m retrieval_rank.predict < prompts-only.jsonl > retrieval_rank/runs/predictions.jsonl
```

Or reuse the in-memory selector:

```python
import torch
from retrieval_rank.selector import Selector

torch.set_num_threads(1)
selector = Selector.load()
code = selector.choose("Implement the Python function solve(values).\nSort the input list.")
```

The Python method returns `""` if no same-arity candidate exists. Keep
the training index, mined pairs, predictions and checkpoints local;
the original [dataset licenses and attributions](../benchmark/OCI_EXTENDED.md)
apply to copied answers. Timings and serialized checkpoint hashes can
differ across environments.

