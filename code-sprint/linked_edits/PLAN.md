# Source-linked wording without spelling the old token

The existing wording model often succeeds when the text names the exact
old token, but struggles with requests about roles in the program. Try
programmatically writing English instructions that refer to source names
and the needed behavior. Do not copy the edited token into the instruction
or train on the separate practical patch audit.

Use the frozen 3,029 one-edit train examples. For about half (stable ID
hash), replace an explicit prompt with the source-linked paraphrase if the
label has a uniquely referred candidate. Controls are the existing literal
and semantic-mixed checkpoints with exactly the same examples, architecture
width, updates, target actions, and vocabulary. Training/validation numbers
must stay separate from the closed English-to-Python comparison.
One source-based candidate compiler applies both architecture outputs.

Measure on the safe subset of the existing 136 one-edit development rows
where the transformation can be described this way. Two independent
wording families (one seen in training, one not); include old literal and
novel semantic controls on the same IDs. Additional contrast counts for
distinct changes to the same source. Test both direct greedy and
source-legal candidate ranking, with no case-based selection.
This still checks train-generated source styles and finite operations,
not a new independent general coding benchmark.

## Small independent practical follow-up

Freeze the second batch of 16 hand-written behavior requests over eight
mini-functions and checkpoint hashes before producing any outputs. Sites
for opposite requests live in the same original source. Both intended
changes, their untouched original, and the behavior after applying the
other intended change are distinguished by 4–5 hand-specified probes.
Reject exact normalized structure overlaps with the training sources and
with the prior 16-task practical audit. Do not select or train on either
audit. Main practical result is source-legal ranking; greedy and explicit
same-ID prompts are controls. Include uniform candidate expectations to
put these small counts in context.

The first scoring attempt was blocked by the freeze checker comparing an
integer-key histogram to a JSON string-key histogram. The comparison now
canonicalizes both as JSON. No predictions existed when this was corrected;
only the checker fingerprint changed in the manifest. The task bytes,
candidate sets, tests and model hashes are identical.
