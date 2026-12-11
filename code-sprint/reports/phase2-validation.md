# Stronger reference and diagnostics (validation, intermediate)

The first result used a sinusoidal encoder/decoder Transformer. A matched
rotary (RoPE) Transformer is a stronger reference, so do not generalize the
first pilot gap. The learned-clock recurrent variant adds a monotonic address
bias, still using soft content reads; it is not truly sparse attention.

| English synthesis model | Seed 17 pass /384 | Seed 83 pass /384 | Training CPU seconds (17 / 83) |
|---|---:|---:|---:|
| Clock recurrence | 188 | 190 | 107.82 / 111.91 |
| Strong rotary Transformer | 148 | 136 | 94.19 / 96.80 |

1200 task updates. In seed17 the 1000-update clock checkpoint also scored 188
under the rotary training budget (89.65 vs 94.19 CPU seconds). Its depth count
was 92/96 vs rotary 52/96 at the full update endpoint. Both unmodified systems
fail nearly all novel literal and wording tasks. A shared reversible prompt
symbol representation recovered literal performance for both; seed17 clock
276 vs rotary 247 over all 384 validation examples. This was not learned from
scratch on completely unrepresented numeric symbols.

## Formulation diagnostic

Same 96 validation tasks and behavioral tests, no numeric symbols.
Clock and rotary both solve 96/96 for familiar style, known aliases and
known connector changes. Moving the same standalone function signature to the
end leaves the same lexical multiset, but drops to clock 0/96, rotary 1/96.
Clock parses only 3; rotary parses 85. Both produce 0 passes on original
held-out wording. This rules out vocabulary novelty as the *only* bottleneck.
[Counts](wording-validation.json) and [fixture](../benchmark/WORDING.md).

## Broader synthetic code and repair

On the separate conditional/list-loop suite, width 96, seed 17, 1500 updates:
memory 278/384, no-cursor 208/384, rotary 156/384, using one guarded greedy
completion per English task. Memory solved 107/128 filtering/sum, 107/128
first/last find, and 64/128 piecewise two-argument tasks. This is promising
but validation and one seed, not broad real-code capability.

In the synthesis+mutation-repair mix, width 96, seed 17, 1200 updates:
memory 108/384 synthesis and 111/378 repairs; original sinusoidal Transformer
4/384 and 3/378; stronger rotary 139/384 and 135/378. Thus the original recurrent
decoder does **not** beat the stronger reference on this repair protocol.
The plain structural-plan target on the original synthesis task did not improve
this pilot (memory 110/384 vs 119/384 without plan, sinusoidal Transformer
7/384 vs 52/384; different target lengths, not a pure runtime comparison).
