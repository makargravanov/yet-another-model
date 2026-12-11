# Stage B: mixed model checkpoints and external audit

The [freeze](frozen-stage-b.json) was written before generating any predictions
on these datasets. Dual was chosen by synthetic validation, against two fixed
Transformer baselines. Both seeds here use width budget 128, slots 8, 24
examples per batch, 1,800 task updates (43,134 total training presentations per
run), and greedy bounded whole-function decoding. Sizes are about 0.53M.

| Backbone + addressing | Seed | Mixed pass /1137 | No full-spec repair /768 | Train CPU seconds |
|---|---:|---:|---:|---:|
| Dual recurrent | 17 | 745 | 474 | 270.81 |
| RoPE Transformer + clock | 17 | 707 | 464 | 294.18 |
| Plain RoPE Transformer | 17 | 632 | 410 | 286.98 |
| Dual recurrent | 83 | 746 | 476 | 283.71 |
| RoPE Transformer + clock | 83 | 703 | 467 | 308.98 |
| Plain RoPE Transformer | 83 | 618 | 403 | 300.80 |

Several repair prompts restate the complete original English specification;
removing the buggy program makes little difference to dual outputs. The
non-repair column removes those prompts, leaving a **small** dual advantage
over the stronger clock-augmented Transformer (10 and 9 tasks), not the large
headline difference. Independent controlled *source editing* went the other
way, with RoPE+clock ahead; see [repair study](repair-study.md).

## Broader transfer audit (no tuning)

Every checkpoint had **0/37** on the fixed compatible public slice and **0/24**
on the independently authored English utilities. The 37-task slice retains
literal assertions and programs supported by our interpreter after static
selection and normalization, not the original 164-task HumanEval benchmark.
This is negative transfer evidence, not an official HumanEval score.

[Compact full results](stage-b-summary.json). Prediction CPU time on our
particular mixed validation and test pipeline is implementation-specific;
different generated token counts and concurrent host load matter. No claim
of a general latency or coding-quality win.
