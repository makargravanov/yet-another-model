# Long request quality: a cheap encoder still needs selective summarization

Fixed 39 source-linked edit development cases, selected by hash across
five families from the alternate wording split. Use the same frozen
source-linked checkpoints and the same exact legal candidates throughout.
Add irrelevant English project boilerplate before or after the one real
request, staying inside the model's 2,048-token limit. There is no new
training or use of test probes for choosing an edit. These are tiny
single-site tasks in a controlled grammar, not actual long-context coding.

| Input framing | Average input tokens | Stencil, passes 17/83 | RoPE, passes 17/83 |
|---|---:|---:|---:|
| Original | 139 | 37/35 | 32/33 |
| Markers, no boilerplate | 167 | 36/36 | 32/30 |
| Boilerplate before | 337 | 35/31 | 32/32 |
| Boilerplate before | 847 | 28/26 | 33/29 |
| Boilerplate after | 847 | 28/25 | 30/28 |
| Boilerplate before | 1,867 | 28/25 | 30/28 |
| Boilerplate after | 1,867 | 28/25 | 31/28 |

Each scalar is out of 39. The test stresses irrelevant text, which is not
equivalent to handling real distant dependencies. Some phrasing and
framing interact with the filler. An over-limit filler length was removed
by token-budget preflight; the reported lengths are shared across all
models. [Detailed measurements](long-request.json)

## Mechanism control on the same 39 requests

Insert an explicitly designated 1,024-token gap between visible code and
the real request. Neither the source for candidate enumeration nor the
actual requested edits change. In one arm the gap contains repeated English;
in another exactly the same-width gap is padding. Stencil additionally
allows swapping **only** the global context vector for one computed on
the clean input, while leaving its attention tape over the full noisy
input intact. This is post-hoc diagnostics with known nuisance boundaries,
not a new deployable quality improvement.

| Condition | Stencil, seed 17/83 | RoPE, seed 17/83 |
|---|---:|---:|
| Original | 37/35 | 32/33 |
| Readable noisy gap | 28/26 | 30/28 |
| Masked gap, same physical positions | 37/35 | 32/29 |
| Mask plus compacting the Stencil clock | 37/35 | Not applicable |
| Noisy tape, clean global vector only | 37/35 | Not applicable |

Restoring the global vector, or masking the gap, reproduces the original
Stencil action **on all 39 cases in both seeds**, not just the same pass
count. Compressing the clock did not help further after masking. Noise
changed 13 or 19 actions (the two seeds) before these interventions.
Thus the weakness isn't just how far apart code and request are: having
unrelated words in the single global summary matters on these cases.
If training a successor, test letting it learn separate request/code
summaries or select regions, rather than expecting cheap local encoding
to make it use all distant context correctly.
[Mechanism data](clock-gap.json) · [CPU timing](CONTEXT_COST.md)

## When the intervening context actually matters

In six additional controlled programs, both lower/upper boundary edits
are legal and distinguishable. Use the same English request about
"a test involving alder" twice, but swap what "alder" means in the
visible glossary. Getting both variants right requires reading that
glossary. Put it immediately before the request or several hundred
tokens away. This addresses a different question from ignoring noise.

Both architectures and seeds score 6/12 individually and **0/6 pairs**
even with the glossary nearby. A small explicit glossary substitution
reaches 7 and 9 of 12 for Stencil (1 and 3 complete pairs), and 6 and
7 for RoPE (0 and 1 complete pairs), without test feedback. A useful
parser reduces the task; the networks still miss some references.
This is a low-count diagnostic with a purposely simple relational
requirement, not a held-out repo benchmark.
[Source and contrasts](alias_gap.py) · [Results](alias-gap.json)
