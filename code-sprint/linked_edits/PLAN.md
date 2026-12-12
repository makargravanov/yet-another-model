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
