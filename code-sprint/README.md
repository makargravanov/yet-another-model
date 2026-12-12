# Code sprint

An English-to-Python coding experiment with matched small models. Primary outcome:
greedy unrestricted code that passes guarded functional tests, not exact text match
or token loss. Source and compact reports live here. Training datasets, downloaded
corpora, checkpoints and logs are deliberately not committed.

[Итоги спринта на русском](RESULTS.md) · [Закрытый тест](broad_mix/CLOSED.md) · [Попробовать правку локально](DEMO.md)

## Comparison rules

- Same input/target data, tokenizer, max budgets and seeds for each paired model
  comparison. Report active parameters, steps, training CPU and decoding time.
- Select candidates on validation. Treat held-out composition, wording, literals,
  program depth and the separately reported public audit as different tests.
- Evaluate behavior with the lab's bounded interpreter; never natively execute a
  generated Python program. Unsupported constructs count as failures in the named
  benchmark. Keep the public slice label; this is not the full HumanEval protocol.
- Compare generated code only; no task-specific output correction applied to one
  model and not its control. Do not claim general coding superiority from a
  restricted synthetic task set.

## English data and public audit

```bash
python corpus/fetch_english.py
python -m unittest -v external.test_preparation
python external/prepare_humaneval_slice.py --reference-check
```

The optional [pretraining corpus](corpus/README.md) is pinned English tutorial text
and selected basic Python algorithms. The external slice is derived by static AST
matching of literal assertions; neither upstream tests nor reference programs run
natively. Public audit data are not used in training or selecting settings. The
prepared answers are kept local and all exclusions counted. Source:
[OpenAI HumanEval](https://github.com/openai/human-eval), MIT licence.

The optional repair set is derived separately in the original split. It changes one
AST operator or literal and retains only a mutation that fails some but not all
cases. No case is revealed in the prompt.

```bash
python external/prepare_repair.py benchmark/data/test.jsonl external/cache/repair-test.jsonl
python reports/paired.py benchmark/data/test.jsonl predictions-a.jsonl predictions-b.jsonl \
  --out reports/paired-test.json
```

## Results and known limits

- [Stage A: pipeline, richer control flow and repair](reports/stage-a.md)
- [Stage B: matched mixed tasks and independent audit](reports/stage-b.md)
- [Genuine local code editing](reports/repair-study.md)
- [Routing across reordered instructions](reports/order.md)
- [Stencil efficiency and held-out extension](reports/stencil-extension.md)
- [Long-input CPU and cache costs](reports/CONTEXT_COST.md)
- [Long-request distractor stress and context-summary audit](reports/LONG_REQUEST.md)
- [Training with unrelated context: no robustness gain](importance_mask/RESULTS.md)
- [Direct Python versus a typed operation language](pipeline_dsl/RESULTS.md)
- [Guard-compatible official MBPP partitions](benchmark/MBPP.md)
- [First natural-data transfer comparison](natural_mix/MBPP-v1.md)
- [Broader English coding validation and stress checks](broad_mix/PRIMARY-17.md)
- [Closed English-to-Python evaluation](broad_mix/CLOSED.md)
- [Scaling from 0.60M to 1.67M](broad_mix/SCALE.md)
- [More distinct training tasks at fixed updates](broad_mix/CORPUS-1800.md)
- [More updates on the expanded pool](broad_mix/COVERAGE.md)
- [English tutorial continuation](broad_mix/TUTORIAL.md)
- [Local-identifier canonicalization](broad_mix/ALPHA.md)
- [Hybrid tokens](broad_mix/HYBRID.md)
- [Non-neural retrieval baseline](broad_mix/RETRIEVAL.md)
- [Code-example context without a copy action](broad_mix/CONTEXT.md)
- [Small learned code-candidate reranker](retrieval_rank/README.md)
- [Copy-or-edit action protocol](broad_mix/COPY_EDIT_PLAN.md)
- [COPY action validation](broad_mix/COPY_EDIT.md)
- [Separate request and code lanes](segment_stencil/README.md)
- [Matched full-function editing baseline](broad_edit/README.md)
- [Matched compact requests to edit existing code](broad_edit_action/RESULTS.md)
- [Two source edits and clause decomposition](compound_edits/RESULTS.md)
- [Semantic instruction coverage for compact edits](broad_edit_action/SEMANTIC.md)
- [Constrained scoring of legal edit actions](broad_edit_action/CONSTRAINED.md)
- [Practical edit transfer audit](edit_transfer/RESULTS.md)
- [Programmatic source links and another practical audit](linked_edits/RESULTS.md)
- [Public I/O examples as a separate task](example_condition/PLAN.md)
- [Results with visible examples](example_condition/RESULTS.md)
- [Reversible names and novel identifiers](natural_mix/ARG-SLOTS.md)
- [Train-only learned-clock initialization controls](prior/clock_init/README.md)
- [Lexical initialization on broader English data](prior/broad/README.md)
