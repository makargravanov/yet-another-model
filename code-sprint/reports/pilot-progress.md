# First pilot (validation only, one seed)

Same 4,096 English-to-Python training rows, lexical vocabulary and batch size,
1,200 optimizer steps with seed 17. Evaluation was greedy whole-function
generation on 384 validation tasks, restricted AST interpreter with hidden
inputs. No model-specific syntax correction or execution. This is a
synthetic benchmark, not public audit / sealed test performance.

| Checkpoint | Recurrent memory | Transformer |
|---:|---:|---:|
| 200 | 1/384 | 0/384 |
| 400 | 48/384 | 0/384 |
| 800 | 98/384 | 1/384 |
| 1200 | 119/384 | 52/384 |

The 1200-step comparison is 305,478 recurrent vs 305,572 Transformer parameters.
At the final checkpoint, all 52 tasks solved by Transformer were also solved by
memory. The recurrent model solved 96/96 unseen combinations of familiar
operations vs 50/96, and deeper chains 21/96 vs 2/96. On novel numbers and
wording both models were nearly useless (1/96 in each for memory and 0/96 for
Transformer).

Optimization time: 112.2 s CPU for memory vs 82.1 s for Transformer. At 800
updates (under the Transformer final budget) the recurrent candidate had 98
functional passes, but this is not yet a comparison to a tuned Transformer.
Greedy generation time over the full validation batch was about 2.0 s vs
3.7 s wall clock on one CPU thread; generated token counts differ, and the
separate random-kernel probe does not show a consistent total latency win.

Example: “reduce modulo 2, then subtract 9, then multiply by 6.” Memory
produced exactly those three operations. Transformer subtracted 6 instead of 9.
See [paired results](pilot-final-paired.json) and [raw checkpoint metrics](pilot-progress.json).
