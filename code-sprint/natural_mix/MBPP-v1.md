# Does adding 64 real coding prompts unlock transfer?

We used the [guard-compatible MBPP partition](../benchmark/MBPP.md)
with 64 distinct human-authored tasks for training, 16 for validation.
The held-out 113 were not used. Each mixed arm replaced 20% of epoch
slots with repeats from the 64. Control and mixed had the same model,
vocabulary, starting seed, steps and number of examples; lengths
differed, so training CPU budget was not equal.

| Model, seed 17 | Training data | Synthetic dev /1146 | MBPP dev /16 | Parsed MBPP /16 | Train CPU s |
|---|---|---:|---:|---:|---:|
| Dual clock + cursor (326,218) | Synthetic only | 697 | 0 | 3 | 221.96 |
| Dual clock + cursor (326,218) | 20% MBPP repeats | 757 | 0 | 3 | 263.67 |
| RoPE + clock (325,978) | Synthetic only | 708 | 0 | 0 | 210.29 |
| RoPE + clock (325,978) | 20% MBPP repeats | 696 | 0 | 7 | 249.15 |

A parser accepting more functions is not functional transfer. For example,
on checking whether two strings are permutations of each other, the
RoPE+clock control emitted a malformed integer-pipeline function with
single argument `xs`. Adding the small real corpus did not solve that
problem. See [compact scores](mbpp-v1-validation.json) for all outcomes.

The optional per-input logit mask prevents emitting an undefined local token
ID (not a Python grammar constraint). It did not raise MBPP-dev passes
above zero for any model. The same-arity prompt-only retrieval comparator
also solves 0/16. Even choosing among every compatible training answer
with access to the evaluator produces a passing program only for 1/16.
None of these runs estimates a full MBPP or HumanEval score.

The synthetic gain for one model and decline for another are exploratory
one-seed results at matched updates, not credible evidence of transfer
from 64 tasks. The next comparison expands distinct English→Python
sources, not the number of copies of these 64 functions.
