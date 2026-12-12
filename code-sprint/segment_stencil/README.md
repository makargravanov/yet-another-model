# Two source lanes did not improve functional pass

Separating a related program from the English request improved syntactic
validity, but **not** the primary result: 11/128 → 9/128 tasks solved with
the hint present. No model solved an MBPP development task in this pair.
Keep the simpler model for now. This is a single seed, not proof that
separation generally hurts. [Preregistered plan](PLAN.md) ·
[Data/engine pins](freeze.json) · [Measured results](validation.json).

## Final checkpoints only

| Source condition | Marked | Segmented | Gained / lost by segmenting |
|---|---:|---:|---:|
| OCI dev, with hint (primary) | 11/128 | 9/128 | +7 / −9 |
| OCI dev, remove hint after training | 2/128 | 5/128 | +5 / −2 |
| MBPP dev, with hint | 0/16 | 0/16 | 0 / 0 |
| MBPP dev, remove hint | 0/16 | 0/16 | 0 / 0 |

Only two of the hinted broad successes were shared. Adding hints at
inference to these same checkpoints gained ten and lost one broad task
for Marked; Segmented gained eight and lost four. A hint can hurt even
when it solves the original problem by itself. Copying that program
verbatim passed 45/128 and 2/16, well above both generators. It does not
constitute generation. No official tests were used.

| Hint outcome on broad dev | Marked with hint | Segmented with hint |
|---|---:|---:|
| Candidate passes | 6/45 | 6/45 |
| Candidate wrong answer or runtime error | 5/75 | 2/75 |
| Candidate rejected by interpreter | 0/8 | 1/8 |

All seven successes in the definite-failure row were different. They
are not proof of program repair: models can ignore context or simply
adapt a familiar pattern. No Marked broad output shared its hint's full
AST. Two Segmented outputs did; only one passed. Hinted broad syntax-valid
outputs increased from 64 to 78, and teacher-forced NLL improved from
1.041 to 1.028. Neither metric captured the drop in functional success.

Two contrasts from [OpenCodeInstruct](../benchmark/OCI_EXTENDED.md)
development (descriptions paraphrased; expressions are **model outputs**):

- `d765b97a`: keep nonnegative numbers. The hint instead kept negative
  ones. For `[1,-2,3,-4,5]`, Marked used `number` instead of its bound
  `num`. Segmented returned `[1,3,5]`, although its condition
  `num >= 0 and num >= 0` was redundant and a second return unreachable.
- `5a7df32f`: reverse a list. The hint also doubled each element.
  Marked generated `return lst[::-1]`, which passes. Segmented generated
  `return [item * x for x in lst]`, where `item` is undefined.

## Paired cost

Seed 17, width 128, vocabulary 1,024, symbols 8, argument slots 4, same
initial values and 603,366 parameters. Same mixed stream of 12,746 rows
(8,922 hinted, the rest unchanged synthetic rows), 1,800 updates each:
43,134 examples, 4,993,943 source and 2,892,300 supervised target tokens
per arm. Validation uses full definition generation, greedy, no retries,
batch size 48 and at most 192 new tokens. No score-based checkpoint choice.

| One-thread CPU or resident cache | Marked | Segmented |
|---|---:|---:|
| Training CPU s | 375.39 | 379.96 |
| Broad hinted generation CPU s | 2.43 | 3.01 |
| Broad hinted tokens emitted | 8,050 | 8,835 |
| Peak broad hinted cache, B48 S220, bytes | 11,333,376 | 11,343,936 |
| Peak broad clean cache, B48 S140, bytes | 7,382,016 | 7,382,016 |

Training cost increased 1.22%. Hinted decoding elapsed CPU includes
different numbers of generated tokens, so it is **not** a controlled
per-token throughput comparison. The earlier long textual separator
changed source length and therefore minibatches; only the marked
control above isolates the effect of segmenting at this budget.

## Design

Both models receive the *same tokens*. Compress the stock textual
separator between the task and retrieved training code to one ASCII
record separator (0x1e, token 33). Leave all words and all code intact.
Keep reversible symbol bindings from the original full prompt, before
the separator substitution. This exactly preserves the previous 854,854
target IDs per unshuffled training file. Removing the hint for the clean
probe also recomputes its numeric bindings as usual: the comparison is
end-to-end, not an isolated change to attention weights.

- **Marked** uses ordinary Stencil over the entire marked source.
- **Segmented** treats the separator as EOS for the request. Before the
  two source stencils it opens four masked columns at that boundary, the
  widest local reach. Invalid cells are zeroed before both steps; hence
  even partial request features cannot depend on the hint via local
  mixing. Remove the gap before storing the tape. Pool the request only.
  The first decoder layer reads only that request. The second layer sees
  both lanes under **one** softmax, but subtracts the learned clock
  distance penalty only on request positions. Hint positions compete on
  content alone. No learned routing parameter and no extra attention pass.
- A batch without a marker calls the original Stencil code. Before training,
  equal initial weights gave bit-identical clean logits and gradients;
  mixed-batch clean rows and full-prefix vs incremental logits matched
  within float tolerance. For the final segmented weights, all 144 clean
  generations replayed byte-for-byte with the ordinary implementation.

The two sources are still scanned densely twice per output token. Cost
remains linear in source length per generated step, not constant.
Segmentation adds one resident Boolean mask per source token and four
temporary columns per sequence at encode time; the two causal target
histories are unchanged. Cache figures count resident source tensors and
steady-state target storage, deduplicating storage views. They exclude
weights, allocator overhead and temporary attention/workspace allocations.

## Reproduce

From the experiment directory, Python 3.12 and PyTorch 2.8 CPU. Prepare
the [pinned strict corpus and prerequisites](../benchmark/OCI_EXTENDED.md),
[synthetic mixture](../combined/) and [MBPP](../benchmark/MBPP.md) caches.
Run these commands only for missing prepared inputs:

```sh
src=benchmark/cache/oci_extended/broad-filtered.jsonl
python -B natural_mix/prepare.py --natural "$src" --fraction .70 --out broad_mix/cache/extended-pair/expanded
python -B -m broad_mix.retrieval_prepare --train "$src"
python -B natural_mix/prepare.py --natural broad_mix/cache/retrieval/train.jsonl --fraction .70 --out broad_mix/cache/retrieval/mixture
```

Check engine and input bytes before running the paired launchers. Use
LF source files: exact hashes are significant. The launchers scope
overrides to their own process and save distinct model IDs. Rerunning
the same command recovers only from matching checkpoints. Avoid concurrent
writers to either arm.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest -v segment_stencil.test_lanes segment_stencil.test_validation
python -B -m segment_stencil.freeze | cmp - segment_stencil/freeze.json
python -B -m segment_stencil.run marked
python -B -m segment_stencil.run segmented
python -B -m segment_stencil.validate
```

The evaluator reads final checkpoints only, freezes both sets of clean and
hinted outputs before scoring through the [guard](../benchmark/evaluate.py),
and checks that each validation hint can be picked using just public
prompt text and the train index. Per-example details and checkpoints are
local under `segment_stencil/runs/`; only [aggregate results](validation.json)
are included here. Training CPU excludes validation and checkpoint I/O.
Generation CPU includes encoding already prepared text but not retrieval
or interpreter checks. Timings are hardware- and workload-dependent.

