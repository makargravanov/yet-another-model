# Does training on one phrasing help with another?

Same narrow, uniquely located token edits and same validated source
functions. Change 1,537 of the 3,029 **training** prompts to a semantic
wording that does not literally show the requested replacement. Select
by a frozen hash, not by success on any dev model. Keep the source code,
target patch, example count, vocabulary, optimizer and model budget
otherwise identical. Compare the original action models and new mixed
wording models, Stencil and RoPE width112/seed17, each 1,800 updates.

Three separate diagnostics on the same 136 dev edits: exact-style literal
requests (no per-branch extra style), semantic template that was exposed
in half of the training prompts, and an independently defined different
semantic phrasing with no exact overlaps to these templates. Do not treat
tests over the same edit IDs as independent sample size. Score actual
compiled code, not action likelihood. The action grammar and unique sites
are restrictive; this is not a test of arbitrary English software changes.

No MBPP or other sealed test input is used; selection and status reports
remain separate from the independent natural-synthesis result.
