# Canonical local names: modest speed gain, no measured transfer gain

The train-only normalization assigns generic local names in first-binding
order where lexical scope is unambiguous. It keeps public formal names,
prompt-visible/literal names and all cases unchanged. Unsafe or ambiguous
classes are identity transformations rather than guessed. All 11,242
guarded case outputs, including types, match before and after the
transform; 667 of 1,169 functions changed. This does not prove equivalence
on unspecified inputs.

In the broad-only tokenizer audit the reference targets are 9.64% shorter.
In the mixed epoch the benefit is diluted by other sources. Both training
arms are the same 603,366-parameter Stencil, which sees the same task IDs and
a shared 1,024-token union vocabulary. Same train seed 17 and updates, but
target lengths can change the length-bucket batching.

| Training target convention | OCI dev /128 | OCI added-case survivors | MBPP dev /16 | Synthetic dev /1146 | Train CPU s |
|---|---:|---:|---:|---:|---:|
| Original names | 18 | 18 | 0 | 680 | 280.17 |
| Canonical locals | 18 | 18 | 0 | 694 | 267.62 |

On OCI, both models solve 11 of the same tasks and 7 different tasks each.
The canonical arm costs about 4.5% less training CPU on this run. There is
no defensible gain on independent human tasks, and one seed does not tell
whether the slight synthetic gain is repeatable. Exact code text is not
a fair comparison across different naming conventions.

[Run counts](alpha-validation.json) · [Differential checks](alpha-stress.json)
