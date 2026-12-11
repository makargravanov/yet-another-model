# Prompt sensitivity controls (validation only)

Run `python -m benchmark.wording`. This reads only pipeline train and validation
data and writes five matched files plus an audit manifest in
`benchmark/wording-data/cache/`. Each has the **same 96 task IDs, references,
and cases**. No predictions enter the construction or the choice of IDs.
Use each file separately with the same frozen checkpoint and greedy decoder;
do not concatenate rows or choose the best prediction across phrasings.

| File stem | Change vs familiar | Mean input tokens | Rows using byte fallback |
|---|---|---:|---:|
| original | Actual held-out-wording validation prompts | 107.77 | 96/96 |
| familiar | Familiar training-style English for the same held-out programs | 52.77 | 0/96 |
| order | Move the independent signature sentence to the end | 52.77 | 0/96 |
| connectors | Replace each `. Then` with `, then` inside the Implement template | 52.77 | 0/96 |
| aliases | Alternate the two familiar descriptions of each operation | 54.15 | 0/96 |

One matched validation task (`b1fce70fa00f78d1`, equivalent to `abs(min(x, 8))`):

- **Familiar:** Implement solve(x) on an integer. Cap it at 8. Then take its magnitude. Return it.
- **Order:** Cap it at 8. Then take its magnitude. Return it. Implement solve(x) on an integer.
- **Connectors:** Implement solve(x) on an integer. Cap it at 8, then take its magnitude. Return it.

The operation order is unchanged. For every row, **order** preserves the entire
token multiset and **connectors** preserves the length. Both reframe known
words rather than adding new vocabulary. **Aliases** changes words and may change
length. These controls are not an automatic paraphrase fix or a new training set.

The numbers above use only the ordinary pipeline training set for fitting the
default lexical tokenizer. The original prompts average 67.21 lexical units
but 107.77 actual tokens after unknown words fall back to bytes. In total, 31
distinct lexical units are unknown. Thus original vs familiar combines vocabulary,
prompt length, and grammar effects. The in-vocabulary comparisons isolate
narrower changes. In runs with external pretraining vocabulary, recompute coverage.
If local symbol slots are active, even a harmless reordering can permute their
IDs via the prompt hash, so positional analyses should use the unslotted control.

For each variant substitute its stem for NAME:

```sh
python architecture/generate.py --checkpoint RUN/last.pt --input benchmark/wording-data/cache/NAME.jsonl --output RUN/NAME.jsonl
python -m benchmark.evaluate benchmark/wording-data/cache/NAME.jsonl RUN/NAME.jsonl
```

These rows are **paired** observations on the same 96 tasks, not 480 independent
tests. Report wins and losses relative to familiar by ID. They measure sensitivity
to the tested phrasings, not comprehension of arbitrary English.
