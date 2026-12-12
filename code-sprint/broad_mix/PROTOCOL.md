# Larger English→Python exposure

Hypothesis: more independent *algorithms and requests*, rather than more
replays of dozens of functions or more parameters, improves transfer.
The proposed extra corpus is a checked train-only subset of the pinned
NVIDIA OpenCodeInstruct release. Its English specifications are
model-generated, not human-written; MBPP train remains human-sourced.
Admission and deduplication are specified by the source adapter.

Repository test prompts are never used as training material. Compare these
datasets and report them separately:

1. **Broad internal validation:** hold out whole normalized AST skeletons
   from the source originally distributed for training. Normalization removes
   local identifier spellings and literal values, retaining repeated-name
   relationships, control-flow and operation identities. It cannot certify
   absence of all semantic near-duplicates.
2. **External MBPP development:** original 16 guard-compatible val examples,
   no change from the preceding study.
3. **Mixed synthetic development:** same 1,146 examples as earlier runs.
4. **Official MBPP test slice (later):** original 113, opened only after
   choosing a frozen comparison; not an official MBPP score.

First paired run: stencil vs RoPE+clock (and plain RoPE if budget), width128,
seed17, 1,800 updates, identical vocabulary and per-example budget. Each
uses mixed synthetic training with 70% of fixed epoch slots replaced by
checked natural/broader English→Python examples. Both receive 8 reversible
numeral IDs and 4 reversible argument IDs. Report decided decode rules and
parameters, training source/target token counts, CPU, and greedy exact
functional pass rates. This can demonstrate useful transfer, not universal
superiority. If a pair wins only on internal validation, treat it as
within-dataset evidence and do not claim independent coding ability.

```bash
python -m broad_mix.prepare --broad benchmark/cache/oci/checked.jsonl
python natural_mix/prepare.py --natural broad_mix/cache/broad-train.jsonl \
    --fraction 0.70 --out broad_mix/cache/mixture
bash broad_mix/run.sh stencil
bash broad_mix/run.sh rclock
```
