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
