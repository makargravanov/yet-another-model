# Does training alone make the global summary more selective?

Role-linked Stencil lost accuracy when irrelevant prose grew around the
real edit request. A mechanism control restored the original pass counts by
restoring the clean global vector with long attention unchanged. Here we
keep the architecture and targets unchanged and expose both models to junk
context in about 22% of the fixed 3,029 training prompts. The noise comes
from benign project-level notes unrelated to the requested edits. It is
placed before or after the named request, in multiple lengths. No token
boundaries are supplied to the model as masks. Raw-token exposure and CPU
cost increase; updates, vocabulary, code tasks and target actions stay fixed.

Run Stencil and RoPE at width112 and 1,800 updates for the same two seeds.
Compare the existing non-augmented source-linked arms to new ones on the
same preselected 39 OCI-dev edits. Evaluate clean control plus before/after
with two longer extents of a **new nuisance-text template**, not a training
or previous context-audit template. Primary score is exact guarded behavior
after a single source-legal action, not format correctness. Archive only
summaries. No retest or tuning of the closed synthesis suite or independent
practical edits. The question is robustness to known-irrelevant English
boilerplate, not solving dependencies that require distant content.
