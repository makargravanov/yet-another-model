# Small natural exposure A/B (exploratory)

This tests the effect of replacing about 2% of the combined **training** rows
with checked short functions. It is not a new held-out public score. Both models
have the same rclock architecture and a single seed. The internal natural split
has only six tasks in five groups, so this cannot establish a general effect.

## Data

Inputs are `combined/cache/{train,val}.jsonl` and the two checked training-only
files in `benchmark/cache/{natural,exercism}/checked.jsonl`. See the upstream
preparation steps and license requirements in `benchmark/NATURAL.md` and
`benchmark/EXERCISM.md`. The unverified 89 rows are not used. Preserve all MIT
notices; copies accompany the local derived cache. Neither this directory's
data-construction code nor the model runs read an external evaluation set.

1. Select whole source groups by ascending SHA-256 rank, two TheAlgorithms
   source modules and three Exercism exercises. Six functions are set aside;
   the other 25 (14 source groups) are available for auxiliary training.
2. Exclude overlap with the internal holdout by ID, normalized prompt and
   normalized reference body. Fit **both** tokenizers on the same unique union
   of 12,746 base examples and 25 auxiliary training examples. The six natural
   validation rows never enter the vocabulary. The control is not blind to
   the vocabulary, but it does not train on the new functions.
3. Control: retain all 12,746 synthetic rows. Treatment: replace 255 uniformly
   sampled row positions (seed 170091) with 10–11 copies of each of the 25
   functions (independently shuffled repetitions, seed 170092). This removes
   74 straight-line, 82 control-flow and 99 repair examples. Both arms have
   the same row count; token counts, length buckets and time need not match.
4. Train for 1,500 updates, seed 17, width 96, batch 24, 8 local number slots.
   Use only the final checkpoint. Both models have 318,918 parameters. Score
   ordinary synthetic validation and the six new internal validation tasks
   greedily under the existing bounded evaluator. A separate **fit** diagnostic
   scores the 25 exposed functions, not additional validation data.

## Reproduce from the experiment root

Set `PYTHON` to the Python executable in the training environment if needed.
Use a fresh runs directory. Repeated launches do not overwrite existing models.

```sh
python -m natural_aux.prepare
python -m unittest natural_aux.test_study
bash natural_aux/paired.sh control
bash natural_aux/paired.sh independent
bash natural_aux/fit.sh control
bash natural_aux/fit.sh independent
python -m natural_aux.report
```

The report cross-checks final checkpoint token tables and parameters, data
fingerprints and prediction provenance. It reconstructs the actual training
schedule (including length buckets and incomplete batches) and checks presented
example, prompt-token and target-token counts against every logged training step.

## Excluded pilot

An exploratory run used seed 17 for both choosing the replacement positions and
shuffling examples. The two pseudorandom streams were correlated. After length
bucketing, the first epoch's five quintiles saw **0, 0, 1, 1, 253** natural
examples. Its scores are deliberately excluded. Replacement and repetition
seeds were separated before comparing outcomes. The control's data, model,
vocabulary and training schedule did not change; it was not rerun.

The corrected treatment's first epoch had **51, 42, 49, 64, 49** natural
examples across quintiles. Both complete epochs presented 255 each, followed
by 216 in the partial epoch: **726 / 35,956** examples, or 27–33 exposures
per distinct function. This is a highly repeated auxiliary set, not 726
independent natural tasks. Interpret training fit and unseen transfer separately.

## Observed results

| Greedy pass on all selected cases | Control | 2% treatment |
|---|---:|---:|
| Synthetic validation | 684 / 1,146 | 670 / 1,146 |
| ↳ Pipeline | 267 / 384 | 277 / 384 |
| ↳ Control flow | 173 / 384 | 153 / 384 |
| ↳ Repair | 244 / 378 | 240 / 378 |
| Internal natural validation | 0 / 6 | 0 / 6 |
| Natural training functions (fit only) | 0 / 25 | 25 / 25 |

All 25 fitted treatment outputs matched the training text exactly, but this
experiment showed **no transfer on the six independent tasks**. Five of six
validation requests included unknown words. All references fit the 192-token
generation limit. Asked for the sign of a number, the treated model tried
`x = x[:-1]` on the integer −10 rather than returning −1.

The synthetic difference was 40 regressions vs 26 gains. Training CPU seconds
were 175.79 and 175.58 respectively. Both checkpoints used the same 545-entry
token table. See `results.json` for aggregate diagnostics. The single seed, tiny
source sample and slight change in synthetic composition rule out a general
claim about the usefulness of natural training.
