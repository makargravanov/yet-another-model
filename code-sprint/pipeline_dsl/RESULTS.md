# A shorter executable plan is faster, not more capable on this pipeline

The existing controlled pipeline partition already includes ordered combinations
of known operations that never appear together during training. Each 384-task
split has 96 each of compositions, depth 5–6, novel literal values, and
alternative English templates. We compare the same source prompts in four
paired conditions: Stencil or RoPE, direct standalone Python or a list of typed
operations that a deterministic compiler renders to Python. It reads no
prompt, reference or tests when compiling a plan. Invalid plans fail.

| Method | Dev passes, seed 17 / 83 | Test passes, seed 17 / 83 | Train CPU s, seed 17 / 83 |
|---|---:|---:|---:|
| Stencil, direct Python | 283 / 289 | **283 / 285** | 97.39 / 96.34 |
| RoPE, direct Python | 242 / 243 | 232 / 245 | 134.11 / 135.88 |
| Stencil, short operation sequence | 157 / 142 | 157 / 143 | 58.12 / 57.80 |
| RoPE, short operation sequence | 190 / 192 | 191 / 192 | 88.12 / 89.57 |

Each architecture has ~0.527M parameters; both output formats get
1,200 updates and 28,744 training presentations. DSL targets take about 560k
tokens vs ~1,498k for the raw Python form by the same tokenizer. At fixed
update count this is not equal target-token exposure. The shorter
representation is cheaper, but it does not help generalization.

On test depth 5–6, direct Stencil passes 92 and 93 of 96, direct RoPE
46 and 57. With compact plans these drop to 1/0 and 2/0. On held adjacent
operation combinations, direct scores are 95/96 and 91/95; DSL gives
73/61 and 94/96. On novel numeric values direct Stencil scores 96/96 for
both seeds (same visible number-slot mechanism as all other arms).
**Every run scores zero on novel wording.** This is better composition
of instructions from a controlled vocabulary, not better code generation
for unfamiliar English requests.

The same metrics are [machine readable](validation.json), with all
fingerprints predeclared in [frozen-models.json](frozen-models.json).
To reproduce from the published sources, generate the original pipeline
split (`python -m benchmark.generate`), then
`python -m pipeline_dsl.prepare` and
`bash pipeline_dsl/run.sh stencil python 17` (repeat combinations).
Checkpoints are intentionally not committed; if creating a new experiment,
freeze your own checkpoint hashes rather than comparing them byte-for-byte
across unrelated environments.
