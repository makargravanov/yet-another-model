# Fixed-horizon CPU cost at longer prompts

Use the trained ~0.603M models from the original width-128 English mixture,
seed 17, one CPU thread and batch one. Concatenate training-only tokenized
prompt fragments and take prefixes at fixed lengths. Measure encode and
cached decode for fixed horizons (do not stop at EOS). CPU process time,
median of five interleaved warm measurements. Excludes parsing/tokenizing,
checkpoint loading and running or testing code; **not** a quality benchmark.

| Source → target tokens | Stencil encode + decode | RoPE encode + decode | RoPE+clock encode + decode |
|---|---:|---:|---:|
| 64 → 64 | 0.74 + 28.80 ms | 1.34 + 35.01 ms | 1.30 + 36.80 ms |
| 1,024 → 64 | 5.11 + 32.68 ms | 25.97 + 40.27 ms | 26.10 + 42.27 ms |
| 2,048 → 64 | 10.22 + 36.90 ms | 84.36 + 43.08 ms | 84.96 + 45.97 ms |
| 2,048 → 256 | 10.34 + 146.44 ms | 84.84 + 177.13 ms | 85.59 + 185.62 ms |

At 2,048 input tokens the encoder used 2.01 MiB of live output tensor
storage for Stencil vs 4.13 MiB for RoPE. After 256 decode steps, live
decoder cache storage was 9.0 KiB vs 352.0 KiB. These are tensor storage
sizes only, not process RSS or peak memory. A local stencil encodes the
input without global encoder self-attention; the decoder still performs
two dense reads over the source at each step. This makes its incremental
history cheap, but does not make the entire pipeline linear in both
the input and output lengths simultaneously.

Repeat with `python -m reports.context_cost` and the existing paired
local checkpoints. [All lengths, checkpoint hashes and results](context-cost.json)
