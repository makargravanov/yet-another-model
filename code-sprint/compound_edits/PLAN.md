# Two independent edits within the same function

One-token edits can look strong while the model only learns one requested
attribute. We compose two safe edits at two different unique token sites
on the same original source. Both edits are applied simultaneously against
original offsets; match an independent pair of AST transformations.
The bounded guard checks all original input probes; accept a combined
task only if the resulting behavior differs from applying **only the
first** and from applying **only the second**, as well as from unchanged
source. Keep final and original normalized structure groups disjoint
from compound training. This produces 619 train examples and 29
held-out development examples (same 29 repeated under three wordings).
No external/official tests.

Train Stencil and RoPE at width112, same full single-edit vocabulary
and seed17, same 1,200 updates, pure two-action supervision. Training
presents fixed literal, reversed and one-literal/one-semantic styles
picked by a prompt-ID hash. Generation must produce exactly two safe
PATCH lines. The compiler sees only original visible code and predicted
edit actions, not case results or expected changes. Evaluation gives:
literal requests in original order; literal requests reordered;
both requests expressed without literally spelling out replacements.
Do not count semantic print-outs as passed unless transformed code passes
every probe. This is structured two-site editing, not general code writing.
