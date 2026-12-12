# Closed English-to-Python evaluation

The manifests for 18 fixed checkpoints and one training-only retrieval
index were committed **before** generating predictions. Neither test
set was used to fit, choose or alter these checkpoints. Each generator
emitted one full function with the same greedy limit; compare behavior in
the bounded interpreter. No raw cases, predictions, or model weights were
published. [Frozen recipes](frozen-closed/selection.json) ·
[Counts and timing](closed-validation.json)

| Predeclared generation cohort | Size | Stencil MBPP /113 | RoPE MBPP /113 | RoPE + clock MBPP /113 |
|---|---:|---:|---:|---:|
| Original data, seed17 | ~0.603M | 1 | 0 | 3 |
| Original data, seed83 | ~0.603M | 0 | 2 | 3 |
| Original data, seed17 | ~1.67M | 2 | 1 | 0 |
| Strict small-pool control | ~0.603M | 2 | 0 | not run |
| Strict expanded pool | ~0.603M | 0 | 3 | not run |
| Expanded pool, 4,500 updates | ~0.603M | 2 | 0 | not run |
| Development-tuned pair | ~0.603M | 0 | 3 (same expanded RoPE) | not run |
| Both receive related-code hints | ~0.603M | 0 | 1 | not run |

**All 18 checkpoints solve 0/40 on the distinct practical suite.** Neither
parameter count nor more updates produces reliable English-to-Python
transfer here. On the official-role MBPP slice, the absolute counts
are too small and rank flips across cohorts. This is the guard-compatible
subset of 113, not a full official MBPP score. The separate 40 are
new assistant-authored exercises, not real repository tasks; contrasts
have four two-request families and none is solved.

| One unchanged function chosen from strict training index | MBPP /113 | Practical /40 |
|---|---:|---:|
| Lexical top1 retrieval | 11 | 0 |
| Frozen 275,107-parameter top10 reranker | 14 | 0 |

On MBPP this recovers four tasks the lexical method misses and loses one
(10 shared passes). Much stronger than these tiny generators on this slice,
but neither method composes a solution to a new practical requirement.
Warm MBPP query cost on CPU averages ~9.08 ms search and ~0.73 ms additional
reranking (index/model build separate). The reranker chooses unchanged
code; do not rank it as if it generated new code.

The artifact remains useful because it separates large synthetic task
wins, cheap memory-backed selection, secure bounded editing actions, and
a **negative result on independent end-to-end synthesis**. A higher pass
rate on any of those first three is not a substitute for the last.

## Interface and failure diagnostics (no reselection)

The primary guard tests call functions positionally. As a secondary API
check, compare the emitted formal names with the explicitly requested
signature. All 113 MBPP-slice prompts provide it. Of 11 lexical passes
and 14 reranked passes, only **2 in each method** also preserve all exact
formal names; retrieval returns a stored function as-is. Different names
can break keyword calls even on a passing row. No such program is
automatically renamed or upgraded in the official counts.
[Signature-only audit of the same predictions](closed-signatures.json)

On the 40 practical requests, the highest syntax rate among 18 models
was 30/40, not zero. That model had 13 runtime failures, 16 wrong outputs
and one rejected candidate among those 30, so fixing syntax alone would
not close the gap. A concrete separate output on an inventory task:
given stock 1, target 7 and packs of 3, return 6 individual items to order.
The expanded-data plain RoPE emitted a well-formed function that
multiplies current stock by pack size and returned 3. It did not infer
the difference-to-target rule, even though its Python was parseable.
