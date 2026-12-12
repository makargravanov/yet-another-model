# Training with extra prose did not make these models robust to new prose

The augmented training arm adds irrelevant English notes to **632 of 3,029**
source-linked requests. Both architectures use identical actions, vocabulary,
1,800 updates and paired seeds. It raises source-token exposure from ~4.78M
to ~8.24M, at fixed example and target-token counts. Neither architecture
nor decoder is changed. All eight model hashes and the unseen boilerplate
template were [locked before inference](frozen-models.json).

| Model, seed | Clean, plain → aug | Unseen before, ~830 tokens | Unseen before, ~1,493 | Unseen after, ~1,493 |
|---|---:|---:|---:|---:|
| Stencil 17 | 37 → 37 | 29 → 23 | 27 → 22 | 27 → 22 |
| Stencil 83 | 35 → 37 | 23 → 26 | 23 → 23 | 23 → 23 |
| RoPE 17 | 32 → 29 | 23 → 17 | 22 → 16 | 22 → 16 |
| RoPE 83 | 33 → 26 | 25 → 21 | 27 → 22 | 26 → 20 |

All outcomes are out of **the same 39 controlled OCI-dev edits**;
"unseen" refers to new nuisance phrases, not new program sources beyond
that existing development split. The augmented Stencil gains on one
moderate-length seed but loses or ties the long-input score. RoPE loses
on both. Not evidence of improved robustness. The fresh boilerplate
length/style differs from training; this does not rule out more targeted
augmentation or an explicit selective summary. A similar-size model
with superficially cheap syntax can still fail to choose a legal edit.

Augmented Stencil uses 173/174 CPU seconds vs 521/515 for augmented
RoPE; the plain matched runs are about 100/204 s respectively. The cost
advantage grows when the encoding workload includes long prompts,
but training with extra prose need not make code editing better.
[Summary JSON](validation.json) · [Plan](PLAN.md) ·
[Separate mechanism audit](../reports/LONG_REQUEST.md)
