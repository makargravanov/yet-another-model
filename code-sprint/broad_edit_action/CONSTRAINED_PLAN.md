# Fixed constrained decoding diagnostic

Does Stencil's advantage survive when both architectures are prevented from
emitting malformed actions? Use existing one-token patch checkpoints only.
Consider the same 22 allowed transitions from visible source; discard edits
with no unique valid AST location before doing any neural scoring. Score the
complete action including EOS by summed log-likelihood with no task-specific
bonus, while measuring unconstrained greedy on the same weights and inputs.
Do not score candidates using unit tests, expected edit, requested output
reference, or change magnitude. The score routine sees only source and prompt.

Evaluate the two seeds on existing OCI-dev literal/paraphrased/semantic/novel
English. Diagnose valid-action count, joint same-site numeric success and CPU
cost; use no new closed-code synthesis predictions. Deterministic grammar is
an intentionally different output scheme, not a way to tune the model after
seeing closed outcomes. Keep timings for the same per-request CPU setup; no
claims about GPU or large batches.
