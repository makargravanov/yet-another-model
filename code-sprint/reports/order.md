# Controlled source-order challenge

The descriptions and desired Python program are identical across each task's
ordered, shuffled and reversed presentations. Only the displayed positions of
explicitly numbered instructions change. Both recurrent dual and RoPE+clock
train on the same mixture of ordered/shuffled examples. No reversible numeric
slots in this arm, so prompt hashes cannot change numeral bindings.

See [functional validation counts](order-validation.json) for both seeds.
Known operations were rendered with the training lexicon; the original
wording-challenge task membership does not represent unseen English wording in
this particular experiment. Unseen literal/depth groups remain tough, so this
is a targeted routing test, not general multi-hop programming.

A prompt-only, explicit-label sorting control restores the original ordered
prompt exactly for every shuffled/reversed validation task in ~1–2 ms for
384 prompts on the CPU. Therefore a deterministic preprocessor can remove
much of the difficulty when labels have this known grammar; stronger claims
require less direct dependencies than numbered instructions.

```bash
python -m order.prepare
bash order/run.sh dual 17
bash order/run.sh rclock 17
python -m order.canonicalize order/cache/val-shuffled.jsonl /tmp/ordered.jsonl --match order/cache/val-ordered.jsonl
```

## Frozen holdout

The same rule was locked before held-out generation (see [protocol](frozen-order.json)).
Counts are functional pass@1 out of 384 per cell.

| Model | Seed | Ordered | Shuffled | Reversed |
|---|---:|---:|---:|---:|
| Dual clock + cursor | 17 | 192 | 192 | 192 |
| Dual clock + cursor | 83 | 193 | 194 | 193 |
| RoPE + clock | 17 | 171 | 67 | 68 |
| RoPE + clock | 83 | 135 | 49 | 42 |

These are the **same 384 tasks** across each row. Stability under reordering
does not imply high absolute synthesis quality. For seed 17, Dual solved the
96 known-vocabulary compositions and 96 familiar-language tasks at all three
orders, and failed all 192 novel-depth/literal tasks. See the [breakdown](order-holdout/summary.json).
