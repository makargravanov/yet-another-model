# Public examples help check candidates, not these two generators

In this **different task** users supply two literal I/O examples per
OCI request and one per MBPP-dev request. Select and train without the
other private checks. Remove all repeats of any public input from every
scored condition. Guard test cases left: 1,023 over 128 OCI requests and
32 over 16 MBPP-dev requests. This is not the independent closed test
or a valid score to directly pool with its zero-shot numbers.

| Method | OCI private-probe pass /128 | MBPP dev private-probe pass /16 |
|---|---:|---:|
| Unchanged lexical top hit | 46 | 2 |
| Unchanged top hit after neural reranking | 54 | 2 |
| First reranked function that passes public I/O examples (fallback to top hit) | 62 | 3 |
| Stencil direct-generation baseline, no examples | 17 | 0 |
| Stencil trained and prompted with examples | 6 | 0 |
| RoPE direct-generation baseline, no examples | 18 | 1 |
| RoPE trained and prompted with examples | 7 | 1 |

A candidate passed the public checks on 87/128 OCI and 5/16 MBPP-dev
requests. This is useful partial verification but does not imply it
passes the remaining cases. Positive inference here comes from
deterministic checking of candidate code on **supplied** examples;
no model or validator gets to choose from private probe results.

The new context-trained generators without any visible examples get
0/128 and 2/128, and both 0/16. Training them costs about 376/608 CPU s
vs 313/434 for the same-sized ordinary expanded-data models.
[Matched run counts](generation-validation.json) ·
[Split](disjoint-validation.json) · [Plan](PLAN.md)
