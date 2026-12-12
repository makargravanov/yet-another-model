# A learned short action, not reranking with hidden tests

A working related program need not be retyped. On the exact same
retrieval-conditioned tasks, keep the full Python training target when
the closest training candidate fails any literal check or has a different
declared formal-argument list. If the candidate passes the **training
query's own checks** and public signature matches, teach the target
`COPY` only. This yields 441 such labels among 2,707 unique training tasks.
Never label from validation or test probes.

At inference, an exact standalone `COPY` expands to the one already supplied
training snippet only if its public signature still matches the input.
Everything else is ordinary direct Python output. The decoder uses no
tests, golden outputs, candidate search or repair; no valid COPY is
assumed where there is no supplied snippet. Both modalities face the
same guard check after decoding.

Compare Stencil and plain RoPE, width128 and 1,800 updates, seed17. Same
IDs, prompts, augmented snippets, train-fitted vocabulary and size as
the ordinary retrieval-conditioned arm, but a shorter set of targets
changes actual tokens, length buckets and CPU. Report selection and
copy-use rates as well as functional pass@1, separately on broad128 and
MBPP-dev16. No claim that a copied output shows program synthesis.
Nothing from this pilot enters held-out tests unless it independently
improves a completed matched cohort in development and is frozen first.
