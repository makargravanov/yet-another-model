# Does the lexical warm start transfer beyond templates?

**A small gain on the internal split, not demonstrated generalization.**
The train-only English/code initializer beat both controls on this seed.
It produced no improvement on MBPP development tasks and no increase over
Random in solutions whose normalized program shape was absent from training.

| Start | Internal /128 | Exact reference | Passes + probes | MBPP dev /16 | Train CPU s | Fit CPU s |
|---|---:|---:|---:|---:|---:|---:|
| Random | 12 | 1 | 11 | 0 | 390.66 | 0 |
| Lexical | 16 | 2 | 13 | 0 | 423.70 | 1.27 |
| Shuffled | 13 | 1 | 12 | 0 | 422.34 | 1.49 |

On paired internal IDs, Lexical gained 10 and lost 6 vs Random; it gained
7 and lost 4 vs Shuffled. On the 94 prompts containing rotated tokens,
Random / Lexical / Shuffled passed 9 / 11 / 9. On the other 34, they passed
3 / 5 / 4. Teacher-forced validation loss did not improve: 1.298 / 1.313 /
1.313. All arms saw 43,134 examples (2,772,198 source and 2,660,324 target
tokens). CPU was not equalized; after a one-off rotation the update loop
is identical, but timings varied on the shared machine.

### Overlap of passing generations with training answers

| Start | Verbatim in train | Same shape in train | Outside train shapes | Outside and passed probes |
|---|---:|---:|---:|---:|
| Random (12 passes) | 4 | 9 | 3 | 3 |
| Lexical (16 passes) | 9 | 13 | 3 | 3 |
| Shuffled (13 passes) | 8 | 11 | 2 | 2 |

Verbatim matches are a subset of shape matches.

## What did the extra passes solve?

A held-out *reference* may admit a different implementation already in
training. All 128 reference solutions use different normalized AST shapes
from those in mixed training. Among the successful **generated** solutions,
the overlap with training is much higher. The code check ignores trailing
whitespace; the shape check uses the holdout's same identifier and literal
normalization. A shared shape can describe a sensible reuse of a standard
algorithm and does not by itself prove memorization. None of the successful
prompts is a verbatim copy of a training prompt.

For example, the Lexical model correctly summed the even integers from
1 through a positive `n` on task `oci/086cfd55…`:

```python
def solve(n):
    return n // 2 * (n // 2 + 1)
```

This exact solution text occurs in mixed training; it is evidence of a
usable answer, not discovery of the formula. Also, three of Lexical's ten
wins over Random ask for vowel counts. Treating every prompt as an
independent new algorithm would overstate the improvement.

As a secondary check, 2,617 perturbed inputs across the 128 internal tasks
were scored with the same bounded reference interpreter as the primary
broad study. These are **reference-consistency** checks only: a factorial
task received an out-of-domain −1, and one reference expects zero vowels
in `AEIOU`. The unmodified development cases remain the main metric.

[Per-prompt overlap and added probes](overlap.json)

## Method

The architecture, tokenizer and schedule match the primary
[broader English benchmark](../../broad_mix/PROTOCOL.md). Only the
initial tied token embedding differs. [The lexical initializer](../lexical.py)
regresses code-token presence on prompt-token presence using the training
mixture. It rotates prompt-only word vectors toward selected code tokens
without changing their norms. The strengths, thresholds and other parameters
are unchanged from the earlier synthetic study. The initializer adds no generation-time features or dictionary lookups.
After a positive Lexical vs Random comparison on internal development
without losing MBPP points, the planned **Shuffled** control rotates the
same 134 rows by the same angles but deranges code targets with a fixed
cycle. This tests whether the actual word–code alignment matters more than
perturbing the initial embedding. The control was conditional, not a
separate replication.

The epoch has 12,746 slots. The 8,922 broader slots repeat just 1,169
distinct tasks (1,105 checked OpenCodeInstruct + 64 MBPP train). The other
3,824 use synthetic specs. The vocabulary is fitted to the same 13,915
training-role rows in all arms. One seed (17), RoPE + clock, width budget
128, 603,746 parameters, 8 numeral and 4 argument slots, 1,800 updates of
up to 24 samples. The evaluation uses **last**, not best-loss checkpoints,
and greedy decoding up to 192 tokens with only a prompt and task ID, before
the guarded case checks.

The 128 internal development problems are OpenCodeInstruct tasks whose
normalized AST groups are excluded from training; their English specs are
model-generated. The 16 MBPP prompts are the fixed compatible development
slice, **not** an official test result. There is no pooled score, no sealed
test evaluation here and no claim of general coding ability.

## Training-only coverage

The fit changes **134 of 1,024** embedding rows with 230 weighted links to
155 target token IDs. This is not a synthetic-only intervention: 116 of
those words occur in 758 of the 1,169 distinct broader training prompts.
Refitting on only those 1,169 rows yields 72 links, 51 shared with the
actual fit. This diagnostic refit is not used for training.

The initializer uses raw lexical forms, merging input case to estimate
weights. The actual learner uses reversible argument and number bindings.
Counting **exact** word/target co-occurrences *after* binding on distinct
broader examples:

- 187 links occur at least once, but only 37 occur in at least five
  distinct pairs. For example, `unique` → `set` appears in 33 and
  `whitespace` → `strip` in 22.
- 19 additional links occur only in the synthetic portion and 24 have no
  exact co-occurrence in either portion under those bindings. Repeated
  examples, case pooling and raw identifier associations can produce noisy
  evidence. For instance, `criteria` → `username` never co-occurs after
  binding.

The affected words appear in 94/128 internal and 10/16 MBPP development
prompts. The split between touched and untouched prompts is descriptive:
training can update every weight, so untouched prompts are not a separate
control arm.

[Training-only coverage audit](coverage.json) ·
[Validation counts, exposure, pairing and hashes](validation.json)

## Reproduce

From the experiment root, with the primary `broad_mix` train, vocabulary,
development files and random `rclock-w128-17` run present:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m prior.broad.audit
bash prior/broad/run.sh lexical
bash prior/broad/run.sh shuffled
python -m prior.broad.report --shuffled
python -m prior.broad.overlap
python -m unittest -v prior.broad.test_overlap
```

The report checks the seed, hyperparameters, vocabulary, train/validation
fingerprints, example and token counts, final checkpoint hashes and task
IDs. Training CPU excludes data preparation, validation, checkpointing and
generation. Initialization is timed separately. The audit is a one-off
diagnostic and is not part of fitting the model.

An optional hybrid tokenizer appeared in the trainer before Shuffled.
Older configs without a tokenizer field were lexical. The report treats a
missing field as lexical and rejects hybrid. The vocabulary and every
encoded prompt/target pair in training and both validation splits were
verified identical across the two lexical code paths.
