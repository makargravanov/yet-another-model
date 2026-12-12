# Two prespecified seed replications

After the original seed 17 validation result (53 vs 45 broad, 2 vs 2
MBPP), repeat **only** the frozen PLAN.md experiment with seeds 83 and 137.
No changes to folds, parameter counts, losses, feature extraction, train
index, comparison labels, input hashes, top-k or evaluation. Keep primary
top-10 and separately report all ablations. Use each seed independently;
no checkpoint averaging, majority vote or post hoc choice of best seed.
Seed 17 remains the primary inference checkpoint. Reuse the same 144
development prompts, never official test data. Report overlap of gains,
not independent evidence from 3 × 144 tasks. Each run is sequential on
a single CPU thread. Any later held-out evaluation is a separate study.

Original PLAN.md SHA256:
088921d4c711c2b12ecc258c7f37c6882b514f3c2cca660d862d22be564857d8
