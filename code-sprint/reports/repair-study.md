# Repair is not the same as regeneration

## Full original specification

The general synthesis+repair mixture had two views of most tasks: full English
behavioral spec alone, or the same spec plus text asking for a bug fix and a
broken program. The combined recurrent dual validated on 279/378 repair
examples; removing buggy code while retaining the fix request gave 280/378 and
all 279 originally successful outputs stayed byte-identical. With numeral
bindings held fixed, shuffling buggy assignment order left 377/378 outputs
byte-identical. Thus those passes are mostly regeneration from the specification,
not evidence of reading the buggy source. The stronger RoPE baseline is more
sensitive to that source (235→148/378 when hidden). Details in
[architecture ablation](../architecture/repair_validation.json).

## Minimal patch without the original task spec

The new prompt supplies only a one-slot edit request and the broken function.
It does not state the overall original functionality. Generated output is the
whole Python function. The narrow request gives the statement number and change;
the model has to read and preserve the rest. Report both behavioral pass and
exact repaired AST (whitespace and parentheses don't affect that AST check).

| Model, seed 17 | Val behavior /378 | Val exact repaired AST | Code masked, val /378 | Frozen holdout behavior /369 | Frozen holdout exact AST |
|---|---:|---:|---:|---:|---:|
| Recurrent cursor memory | 198 | 195 | 0 | 190 | 189 |
| RoPE + clock bias | 273 | 271 | 0 | 276 | 274 |

Both share reversible numeral slots and 1500 steps. Training CPU seconds about
195.3 vs 201.9. The Transformer is clearly better in this comparison. The
masked-input control is behavior, not a standardized code-editing challenge.
The artificially local mutation family is still much easier than real debugging.
[Freeze](frozen-edit-a.json); reproduction: python -m patch.prepare and patch/run.sh.

## Public execution feedback and budgeted sampling

Four cases are designated public before any model prediction; all remaining
cases decide the score. A second-generation model saw only the first public
failure. Training used either static mutation repairs or real training-only
mistakes from early checkpoints, plus direct synthesis. Seed17 original
clock/RoPE pair on validation:
- Static feedback mixture: clock 192→192 /384, RoPE 157→158.
- Early-model mistakes mixture: clock 187→187 /384, RoPE 156→157.

Unrestricted sampling up to four total candidates with selection only on public
cases: clock with numeral slots 276→281 /384, rclock 284→284, RoPE 247→247,
at about 1.76–1.84 attempts per task. Thus neither protocol is an established
gain on this benchmark.

A non-neural single-mutation search baseline on synthetic wrong programs got
186/378 on remaining cases after four public probes, 259/378 with eight public
probes, under one CPU second in this narrow setting. Its edit family deliberately
matches our generator; it is neither an architecture comparison nor a general
edit engine. It shows why generator-aware baselines matter.
