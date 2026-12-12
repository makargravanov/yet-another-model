# More diverse English→Python training: width 128, seed 17

The working set was 1,105 NVIDIA OpenCodeInstruct training tasks plus 64
human-authored MBPP training tasks, replacing 70% of fixed epoch slots.
Same train-only vocabulary and batch stream, 43,134 examples,
2,660,324 target tokens and 2,772,198 source tokens for each 0.603M model.
No official MBPP test examples were used. Full-function greedy generation,
guarded functional pass@1, no native execution or output repair.

| Model | OCI internal dev /128 | OCI survivors under added cases /128 | MBPP dev /16 | Train CPU s |
|---|---:|---:|---:|---:|
| Stencil | 17 | 16 | 0 | 267.84 |
| Plain RoPE | 15 | 14 | 1 | 373.77 |
| RoPE + clock | 12 | 11 | 0 | 390.66 |

This is one seed on the table above. Stencil trains about 1.4× as fast as
plain RoPE at equal updates, but two additional OCI successes are not a
general quality win and the independent MBPP development measure does
not favor Stencil. For the internal dev split, exact normalized fine
structure was held out; 38 of the 128 still share one of 36 coarser skeletons
with training. OCI instructions, code and probes were model-generated, not
written by human benchmark authors. See [training adapter](../benchmark/OCI.md).

Example: given `"abcdef"` and 2 right rotations, Stencil produced the
correct `"efabcd"` by reducing `n` modulo string length and concatenating
`s[-n:]` with `s[:-n]`. That is a functioning Python answer, not evidence
of having invented an unfamiliar class of algorithm. Examples of other
successful tasks include iterative factorial and sorting then selecting
the smallest `k` items.

The extra-case check derived 2,617 distinct literal cases across 128 tasks
via input perturbations and the bounded **reference** interpreter. It discards
invalid reference inputs and compares previously passing candidates against
reference outcomes. This is diagnostic differential consistency, not a
guarantee the inputs meet every informal restriction or semantic equivalence.
Providing only the explicit public function signature as a decoder prefix
left functional counts unchanged for these three model/loadout pairs.

[Counts and fingerprints](primary-17-validation.json) ·
[Differential check](first-stress.json) · [Locked setup](frozen-setup.json)

At an approximately matched CPU budget, the latest saved checkpoints under
267.84 seconds give Stencil 17/128 (step 1800, 267.84 s), RoPE+clock 13/128
(step 1200, 263.41 s) and RoPE 15/128 (step 1200, 253.04 s). All three give
0/16 on MBPP dev at those checkpoints. This compares observed steps with
the same planned schedule, not interpolated or equal-time-tuned runs.
[CPU-matched numbers](near-cpu-summary.json).
