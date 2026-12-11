# Training-only prompt framing control

The aim is to measure robustness to formatting and task framing, not to
demonstrate comprehension of unrestricted English. Because this protocol and
the evaluation templates share an author, the transformation is deliberately
narrow. It never substitutes new operation words, relabels answers, reorders
operations, or moves the signature to the end.

```sh
python -m benchmark.generate
python -m benchmark.paraphrase_train
python -m benchmark.paraphrase_audit
python -m unittest benchmark.test_paraphrase_train
```

The reframer reads **only** the ordinary pipeline training file, using its
English prompts, family labels and opaque IDs to derive new framing. It copies
all other fields unchanged in original order. It retains about 40% of each
family verbatim and gives each other task one of four generic layouts: question,
bullets, short labels, or a trailing type constraint. No extra examples or
optimization steps are implied. The default output is
`benchmark/cache/paraphrase/train.jsonl`, with a sibling manifest.

Fixed seed 814: 4,096 tasks, of which 1,638 unchanged; 615 questions, 615 bullet
lists, 614 labelled prompts, and 614 with trailing input types. The file hash
is `bbc82f29603ecd285c6fe0856bbdeeb15875a064af1bfd12713170245dcfd2a9`.
Mean lexeme count increases from 54.06 to 58.61. IDs, target code, tests, and
all other non-prompt fields have the same digest before and after.

A separate read-only audit takes the already generated artifact. It compares
one-way hashes of lowercased alphanumeric prompts and 4-, 6- and 8-token
windows. On the fixed artifact it found no shared task ID or prompt with either
evaluation split and no **new** n-gram of those sizes that occurred in either
evaluation split but not the original training prompts. Known shared operation
phrases are intentional. This is a finite contamination check, not an assurance
of conceptual independence. No predictions enter either process.

For attribution, pair models on the same reshaped file and tokenizer. An
unmodified training control can fit the vocabulary from the reshaped file too
(`--vocab-train benchmark/cache/paraphrase/train.jsonl`); otherwise changes in
vocabulary and parameter count also enter the comparison. Input lengths still
differ. If prompt-specific numeral slots are enabled, rewrites can also change
the slot permutation. No benchmark or model result is implied by these controls.
