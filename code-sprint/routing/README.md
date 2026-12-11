# Coarse-to-fine reader probe

Split the encoded prompt into blocks of eight tokens. Compare the decoder query
to each block's key centroid, keep two blocks, then compute token scores only for
these blocks. This avoids computing token scores for all prompt tokens; it does
not avoid the full prompt encoder or the full encoded prompt state. The local
cursor prior now runs over block positions. The trainable parameter set is
identical to dense CursorMemory, but the memory semantics differ.

Correctness tests require reading *all* blocks, without coarse-score weighting,
to reproduce dense attention including masks. They also check incremental
against full-prefix inference and finite gradients. These are mechanics, not
evidence of coding quality.

```bash
python -m unittest -v routing.test_blocks
python routing/bench.py
```

Random-weight CPU microbenchmark, batch 1, 64 decode tokens, five paired repeats.
The implementation increases decode latency at 64–1024 prompt tokens; the
top-k/gather overhead outweighs saved dot products there. At 4096 prompt tokens
the median decode times were about 119 ms routed vs 134 ms dense while several
other jobs were active. The noisy encoder times vary even though both use the same
encoder. No coding-trained weights or real-context quality comparison in this
probe, and no short-context speed win. [Raw metrics](../reports/routing-speed.json).
