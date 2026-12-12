# Programmable source links help on controlled descriptions, not on independent edits

Use an AST to replace the exact old token in 1,406 of the 3,029 training
prompts with an English description of the behavior and a nearby named
expression. For example, “For the test involving `amount` and `price`,
include the boundary case.” Training target still says which one-token
change to make; model, vocabulary, total updates and number of examples
stay matched within a pair. This is data augmentation, **not** copying
features into the weights or giving the correct AST target at inference.

## Matching sources and tests exactly across four renderings

The development subset contains the same 130 edits (83 source groups)
under all four request styles. The table uses source-legal candidate ranking,
with one answer and no test-guided candidate choice.

| Model and training prompts | Explicit (17/83) | Novel wording, old token stated | Linked form seen in train | Different linked form |
|---|---:|---:|---:|---:|
| Stencil, original | 130/130 | 102/100 | 79/62 | 58/62 |
| Stencil, earlier semantic mix | 129/130 | 114/118 | 90/85 | 69/70 |
| Stencil, source-linked mix | 129/130 | 98/102 | **128/128** | **120/118** |
| RoPE, original | 130/130 | 80/66 | 68/68 | 72/69 |
| RoPE, earlier semantic mix | 129/129 | 94/78 | 75/61 | 73/67 |
| RoPE, source-linked mix | 129/129 | 92/94 | **128/128** | **89/89** |

Each entry lists two scores out of 130, not a fraction. The source-linked
Stencil solves both variants of the same-site numerical change in
9 and 10 of 10 families under alternate phrasing; RoPE gets 2 and 6.
Training cost for linked Stencil 102.27/99.80 CPU s versus 204.22/203.26.
There is some transfer to a held paraphrase of this task, but Stencil
loses part of its advantage on the old-token-stated wording.
[Development counts and controls](validation.json)

## New shape-disjoint practical requests

Eight separate functions; 16 hand-written behavior requests; distinct
from the training and earlier practical set by normalized AST shape.
Same exact source for two requests per family, and every individual
expected edit beats the original and the other edit under the probes.
All 12 checkpoints fixed before predictions. Use the same candidate
grammar for all; a uniform pick from the valid candidates has expected
score 5.92/16 and 1.17/8 fully resolved pairs.

| Training prompts | Stencil, natural constrained | RoPE, natural constrained |
|---|---:|---:|
| Literal | 8/8 | 9/5 |
| Earlier semantic mix | 9/9 | 5/7 |
| Source-linked mix | 8/8 | 10/5 |

Counts here are seeds 17/83, **out of 16 each**. The strong internal result
does not carry over. Explicit token-level controls achieve 15–16/16
once the grammar is enforced; natural instructions without the
grammar score at most 4/16. At best only two same-source families
get both natural requests right, regardless of training data variant.
The practical samples are intentionally small; they do not prove
the new variant is worse in general either.

[Practical cases](practical_cases.py) · [Frozen cohort](practical-frozen.json) ·
[Practical metrics](practical-validation.json) · [Protocol](PLAN.md)
