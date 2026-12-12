# Practical patch transfer audit

This is a new bounded edit task, **not additional general synthesis**.
Eight short hand-written Python functions, two different practical English
requests per function, at least four hand-specified I/O checks per request.
No token name is needed to interpret the natural request. The expected
answers are expressible in the original 22-transition one-token patch
grammar, but the requests do not generally spell out source tokens.
One drafted family was removed before inference because its normalized
source overlapped the training corpus. Publish this fixture and the checkpoint/config freeze before generating.

For each family verify original and other-request candidate both fail
the selected tests, and exact single-edit reference passes. Include two
views of the same 16 requested changes: natural with program semantics
(or named variables), and an explicit template control. Report single
passes and how many families get **both** requests right. Compare existing
Stencil and RoPE seed17 and seed83 original and mixed-wording models,
greedy and grammar-constrained, without further training. Compare each
model on the same fixtures, no selecting settings from this audit.
These are hand-written realistic mini-functions, not edits from projects.
