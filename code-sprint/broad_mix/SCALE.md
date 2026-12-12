# Width scaling at the same broad training exposure

All six models use the same token IDs, train/development data, seed17
and 1,800 paired updates. Parameter counts are approximately matched
within width. A larger width is not an equal CPU comparison.

| Model | Parameters | OCI internal dev /128 | MBPP dev /16 | Train CPU s |
|---|---:|---:|---:|---:|
| Stencil, 128 | 603,366 | 17 | 0 | 267.84 |
| RoPE, 128 | 603,392 | 15 | 1 | 373.77 |
| RoPE + clock, 128 | 603,746 | 12 | 0 | 390.66 |
| Stencil, 224 | 1,668,750 | 22 | 0 | 628.67 |
| RoPE, 224 | 1,668,428 | 20 | 0 | 831.62 |
| RoPE + clock, 224 | 1,669,038 | 15 | 0 | 858.63 |

The 1.67M Stencil takes ~24% less CPU than plain RoPE in the matched width
comparison, with two more internal solves in one seed. Its own internal
gain from 0.60M to 1.67M is five tasks and costs over twice the CPU.
All three larger models solve zero of the 16 MBPP-development tasks.
The internal tasks do not by themselves establish generalization beyond
nearby training algorithms: simple train-code retrieval solves 42 of the
same 128, and uses far less computation (while testing a different method).

The differential reference check retained 22/22, 19/20 and 14/15 of the
larger models' original OCI successes. Some perturbed inputs can differ
from a task's informal domain; diagnose consistency, not benchmark validity.
[Scale counts](scale-validation.json) · [Additional guarded cases](scale-stress.json)

## Repeat the smaller model with seed 83

| Model, width 128 | OCI internal dev /128 | MBPP dev /16 | Synthetic dev /1146 | Train CPU s |
|---|---:|---:|---:|---:|
| Stencil | 19 | 1 | 708 | 287.72 |
| RoPE | 20 | 0 | 345 | 410.67 |
| RoPE + clock | 17 | 0 | 517 | 426.24 |

The speed advantage persists; superiority over plain RoPE on internal
English generation changes sign between seeds (17 vs 15, then 19 vs 20).
The independent validation results are too sparse for a sensible ranking.
[Repeat counts](primary-83-validation.json).
