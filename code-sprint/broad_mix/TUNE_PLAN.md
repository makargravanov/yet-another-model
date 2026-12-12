# Equal learning-rate search for the broad generator comparison

Rationale: one plain small-corpus variant nearly collapses on the
synthetic validation set despite training; using a single optimizer
rate for all architectures could disadvantage the controls. Both Stencil
and plain RoPE receive the exact same grid (0.001, 0.002, 0.003), seed17,
0.603M parameters, strictly matched expanded training/vocab, and 1,800
examples streams by optimizer updates, with the original 0.002 arms reused.
No changes to data, decoding, test roles or length limits.

Report every cell on internal OCI and independent MBPP development plus
synthetic dev. Choose the top full-generation contender for each
architecture by greater internal functional passes; tie-break by MBPP-dev
functional passes, then lower training CPU. Mark the comparison tuned on
development and retain both untuned 0.002 controls. Any added held-out
test checkpoint is frozen before either test is opened. Do not select by
teacher-forced loss or by MBPP test. These are exploratory one-seed pilot
tuning outcomes, even if a rate helps.
