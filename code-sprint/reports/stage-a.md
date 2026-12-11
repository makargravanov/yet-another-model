# Stage A: fixed synthetic held-out results

The [freeze manifest](frozen-stage-a.json) records data and checkpoint hashes
before any test predictions. Model choices were based on validation only.
Behavioral pass@1, one unrestricted greedy full Python function per prompt. For
same-suite rows, width, tokenizer policy and scheduled optimizer updates match.
Scores on different task suites should not be pooled as a single general
coding score.

| Suite | Candidate | Seed 17 | Seed 83 |
|---|---|---:|---:|
| Ordered, raw numbers | Recurrent clock | 190/384 | 191/384 |
| Ordered, raw numbers | RoPE Transformer | 145/384 | 143/384 |
| Ordered, shared reversible number slots | Recurrent clock | 263/384 | 283/384 |
| Ordered, shared reversible number slots | RoPE Transformer | 242/384 | 251/384 |
| Ordered, shared reversible number slots | RoPE Transformer with clock bias | 284/384 | 273/384 |
| Control flow, separate suite | Recurrent cursor memory | 216/384 | 224/384 |
| Control flow, separate suite | RoPE Transformer | 154/384 | 192/384 |
| Specification + wrong program | Recurrent clock | 184/369 | not run |
| Specification + wrong program | RoPE Transformer | 144/369 | not run |

The 32 extra independent generated inputs per task changed none of the
listed ordered or control-flow pass counts. This strengthens the behavioral
check within the defined task distributions; finite probes do not prove
general equivalence. The absolute control-flow numbers are lower than validation,
and the size of the advantage varies between seeds.

Clock bias transferred to a Transformer of comparable size. Recurrent clock
did not win both seeds against that stronger control. This supports the value
of the inductive bias, not a blanket claim that recurrence beats attention.
On the full-spec repair suite, the program can sometimes be regenerated from
the specification without using the broken source; the result alone does not
demonstrate source-preserving editing. New minimal-edit and public-feedback
controls are separate experiments.

[Detailed compact results](stage-a-holdout-summary.json). Checkpoints stay
local; no source corpora or predictions are included in GitHub.
