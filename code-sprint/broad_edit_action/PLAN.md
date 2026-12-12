# A bounded patch action instead of re-emitting a full function

On the exact same 3,029 guarded OCI edit training tasks and 136 fixed
development edits as the full-function baseline, change only the
supervised output format. Output `PATCH OLD TO NEW`. A tiny, deterministic
compiler replaces the unique source token by that token, checks the
one supported action syntactically, and returns the full source with the edit.
An invalid/ambiguous action fails. The compiler does not receive expected
replacement labels or private tests; it reads only the user-supplied code
from the prompt, and the model-produced action. Every train action reproduced
its intended reference source exactly before fitting.

Compare Stencil vs plain RoPE, width112, seed17, same train-only full-code
vocabulary, 1,800 paired updates, no slots or pretraining, same proper
candidate compiler for both. Also show the full-function models trained
on precisely the same prompts to distinguish savings from the different
task interface. Hidden probe pass@1, valid actions, actual CPU training
and decode cost. Development variants include literal requests, unfamiliar
case-preserving instruction phrasing and semantic wording that does not
literally reveal the replacement token. All three are the exact same edits
with the same private probes, not three independent test sets.

Because the grammar permits only one unique token site and a set of
safe replacements, a rule-based editor can be excellent. This is a
narrow actual editing task, not a measure of whole-repository fixes,
program synthesis or changes to the main sealed English code tests.

Only the final fixed update checkpoint is used. The existing trainer's
teacher-forced monitor expects verbatim function targets; its token loss
is not a comparable edit-action measure or a selection criterion.
