# Compare training diversity at fixed updates and vocabulary

Strict small pool 1,091, strict expanded pool 2,707; 61 same human-authored
MBPP-training functions included in each, the rest from the guarded OCI
source. Each base record is the exact expanded prefix. Both avoid
the same frozen internal development prompts, body fingerprints and coarse
structure groups. A single shared 1,024-token vocabulary from expanded
**training only** is used in each pair. The fixed 70% mixture exposure
repeats each unique expanded example less often than in the small pool.

| Model, 0.603M | Training pool | OCI dev /128 | MBPP dev /16 | Synthetic dev /1146 | CPU s |
|---|---:|---:|---:|---:|---:|
| Stencil | 1,091 | 23 | 1 | 684 | 289.97 |
| Stencil | 2,707 | 17 | 0 | 745 | 313.25 |
| RoPE | 1,091 | 18 | 0 | 9 | 395.09 |
| RoPE | 2,707 | 17 | 1 | 300 | 434.47 |

The larger material helps preserve earlier synthetic training in this one
setting but does not increase internal OCI passes at 1,800 updates. The
quality difference on the 16 MBPP problems is too sparse to rank either model
or source. Results from weak or collapsed plain RoPE synthetic arms do not
establish general superiority. Repeat counts matter: at the same fixed
mixture fraction and number of paired batches, the small pool gets about
2.48× as many presentations of any individual natural-training task.
A separate long-budget comparison tests the tradeoff, not a pure effect
of data at equal total compute.

[Run metrics](extended-1800-validation.json) ·
[Train-only source and exclusions](../benchmark/OCI_EXTENDED.md)
