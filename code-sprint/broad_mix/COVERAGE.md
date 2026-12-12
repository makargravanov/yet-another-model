# More training on the larger vetted pool

The 2,707-task pool received 4,500 updates (2.5× 1,800) at the same
0.603M width so the expected repeated presentations per unique natural
task are close to those of the 1,091-task control. This exchanges compute
rather than fixing it. Same corpus, labels, tokenizer, seed17 and data
stream between the two long-budget models.

| Model, expanded source | Updates | OCI dev /128 | MBPP dev /16 | Synthetic dev /1146 | CPU s |
|---|---:|---:|---:|---:|---:|
| Stencil | 1,800 | 17 | 0 | 745 | 313.25 |
| Stencil | 4,500 | 19 | 0 | 728 | 737.11 |
| RoPE | 1,800 | 17 | 1 | 300 | 434.47 |
| RoPE | 4,500 | 18 | 1 | 537 | 1,078.27 |

More repetition on the larger dataset brings little additional development
accuracy. The largest apparent effect is restoring familiar synthetic tasks
for the RoPE run, not improving independent human-authored prompts. The
shorter 1,091-task Stencil branch still gets 23/128 and 1/16 at ~290 CPU s.
These development results are insufficient reason to jump to a much
larger parameter budget. [Long-budget run counts](coverage-validation.json)
