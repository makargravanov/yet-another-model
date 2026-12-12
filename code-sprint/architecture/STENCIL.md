# Local stencil reader: an exploratory alternative to the recurrent backbone

**Scope.** The pipeline pilot motivated a follow-up on the same mixed
validation prompts as [the recurrent study](MIXED.md). The working assumption
is that small local windows and a scalar coordinate may be enough for the
ordered English transformations, but discarding the recurrent vector could
hurt branches and loops. This is not a new held-out result. The original
selection remains frozen. Both seeds here reuse the exact same 384 or 1,146
prompts, respectively.

## Architecture

Instead of GRUs or decoder self-attention, `stencil` uses two local residual
mixers on each side. Each projects a concatenation of normalized vectors at
specific neighboring offsets. The source first mixes −1/0/+1, then −4/−2/0/
+2/+4. Both target layers mix 0, −1, −2, −4 and −8. Thus **each layer**
needs only the eight most recent vectors between generation steps, but
two stacked layers can propagate signals across more than eight tokens.

The decoder also sees a pooled source summary. At both layers it reads the
same dense key-value table built from source tokens. A learned cumulative
coordinate penalizes distance between the position of each source token
and the current decoder position. Increments are 0.4–1.6 and start at 1.
The only target state extending indefinitely is the scalar position;
the source table still grows with the prompt. No future target, task family,
solution grammar or unit test is passed into generation.

## Narrow pipeline pilot

Width 96 budget, 1,200 updates, 28,744 training examples per run. Each pair
of numbers denotes seeds 17 / 83. Within each tokenizer the batches match
exactly. Chosen checkpoints are the final ones, not validation optima.

| Model | Plain tokens /384 | Train CPU s | 8 numeral slots /384 | Train CPU s |
|---|---:|---:|---:|---:|
| Stencil | 192 / 192 | 64.31 / 63.97 | 283 / 283 | 64.19 / 62.35 |
| Recurrent clock | 188 / 190 | 107.82 / 111.91 | 276 / 284 | 107.44 / 108.68 |
| RoPE | 148 / 136 | 94.19 / 96.80 | 247 / 251 | 93.79 / 92.66 |
| RoPE + clock | 185 / 184 | 99.50 / 98.27 | 284 / 272 | 97.96 / 94.95 |

The 305,550-parameter stencil solved all 96 composition and 96 depth
prompts at both seeds, but none of the 96 new literals or 96 unfamiliar
wordings. With slots (306,318 parameters) it solved 96 literals, 94 / 93
compositions and 93 / 94 depth prompts, still no unfamiliar wording.
Numeral copying improved because of **reversible preprocessing**, not
because the model learned multi-digit reasoning. The slotted model's edge
over the stronger Transformer was not robust across seeds.

Data: `validation.json`. Single-thread fixed-ID medians at 64 → 128 tokens
(batch one; seven repeats; plain-token widths): stencil 0.64 ms encode +
48.84 ms decode, recurrent clock 1.86 + 45.22, RoPE 1.17 + 67.84, and
RoPE + clock 1.09 + 69.82. With 1,024 prompt tokens the stencil encoded
in 4.19 ms vs RoPE's 18.39 ms. This is specific to these implementations,
CPU and token shapes. See `stencil_timing.json`.

For the nearest saved training CPU times, the 1,200-step stencil meets the
800-step controls. Without slots, RoPE solved 144 / 129 (62.00 / 65.99 s)
and RoPE + clock 185 / 185 (66.19 / 65.96 s). With slots, RoPE solved
240 / 239 (60.76 / 61.73 s) and RoPE + clock 283 / 271 (65.41 / 63.00 s).
See `stencil_pipeline_cpu.json`. This comparison uses different numbers of
tokens and different points on the learning-rate schedule.

## Mixed prompts: fixed follow-up

The [prospective plan](stencil_plan.json) fixed the final checkpoint and
seeds before training the mixed stencil. All models use width 128, eight
numeral slots, no argument slots, no pretraining, 1,800 updates, identical
43,134 examples per model per seed (2,236,649 / 2,236,788 target tokens).
Greedy complete functions, no reranking, 192-token cap, guarded functional
scoring. Primary count: the 768 synthesis and control-flow tasks, **without**
full-specification repairs. Repairs duplicate specifications and a model can
solve many by ignoring the provided faulty implementation entirely.

| Model | Parameters | Primary /768 | All /1,146 | Train CPU s | Generate all CPU s |
|---|---:|---:|---:|---:|---:|
| Stencil | 532,966 | 480 / 458 | 758 / 718 | 183.13 / 185.45 | 7.31 / 6.12 |
| Recurrent dual | 533,642 | 474 / 478 | 753 / 758 | 270.81 / 283.71 | 8.57 / 8.02 |
| RoPE | 533,044 | 408 / 398 | 643 / 635 | 286.98 / 300.80 | 14.97 / 13.57 |
| RoPE + clock | 533,398 | 471 / 473 | 737 / 727 | 294.18 / 308.98 | 14.60 / 13.06 |

The stencil solved all 288 familiar-wording synthesis tasks at both seeds:
all 96 each of new compositions, greater depth and held-out literals. On
control flow, it solved 192 / 170 of the 192 familiar-wording prompts. It
solved **zero** of the 288 unfamiliar-wording prompts at both seeds, or
0/384 including repairs. Of all 1,146 outputs, 951 / 750 parsed and
758 / 718 matched the references after trimming trailing whitespace. One
output in the first seed hit the cap. The stencil has a consistent speed
advantage in this CPU setup and beats plain RoPE on these validation tasks.
It does **not** consistently beat the clocked Transformer or recurrent dual
on quality. The weak wording result rules out a broad coding claim.

The closest saved training CPU checkpoints are step 1,200 for all controls:
dual 474 / 426 (182.04 / 187.71 s), RoPE 389 / 377 (191.45 / 203.61 s),
RoPE + clock 449 / 474 (196.10 / 209.04 s). Stencil is still at 1,800.
This is approximate: the second RoPE + clock run exceeds the smaller budget
by 23.59 s. With a strict ceiling, most controls drop a full checkpoint
to step 600, leaving roughly half their budget unspent. Do not interpret that
gap as the quality difference at equal compute. Both rules and token counts
are in [the paired comparison](stencil_comparison.json) and the associated
`mixed_curves_*.json` / `stencil_curves_*.json` files.

### What changes in the answers

Seed 17: “Write solve(xs) for an integer list. Find the first v where v
modulo 6 equals 1. Return v for that item, or 7 if absent.” Stencil produced:

```python
def solve(xs):
    for v in xs:
        if v % 6 == 1:
            return v
    return 7
```

Dual instead returned `v % 6`. For `[13]` the difference is 13 versus 1.

Seed 83: “Implement solve(xs) on a list of integers. Keep items v where v
is odd and above 5. Sum v over them, or return 0 if none.” Both models
generated the correct loop, but the stencil began it with `total = �`
(an invalid decoded token) rather than dual's correct `total = 0`.
These are illustrative short disagreements, not randomly sampled examples.
Full examples: `stencil_validation_17.json` and `stencil_validation_83.json`.

### Generation cost

The all-prompt times above include tokenization and detokenization, batch 48.
Output lengths differ: stencil 63,994 / 68,094 tokens, dual 74,410 / 67,375,
RoPE 75,645 / 68,673, RoPE + clock 69,018 / 67,571. For equal lengths,
these are median CPU milliseconds over seven **fixed-ID** runs (batch one).
Prompt storage is excluded from decoder cache bytes.

| Model | 64→128 encode + decode | 1,024→128 encode + decode | Cache bytes at 64→128 |
|---|---:|---:|---:|
| Stencil | 0.80 + 55.00 | 5.79 + 63.13 | 9,220 |
| Recurrent dual | 2.04 + 62.49 | 29.05 + 84.30 | 1,284 |
| RoPE | 1.40 + 66.05 | 27.99 + 77.50 | 180,224 |
| RoPE + clock | 1.58 + 73.35 | 26.60 + 80.64 | 180,228 |

The source tape still costs memory (stencil: 66,368 bytes at 64 tokens,
1,054,208 bytes at 1,024), and reading it costs time per generated token.
These numbers do not estimate the accuracy of long-context reasoning.
Fixed-ID inputs, other shapes and storage: `stencil_mixed_timing.json`.

### Source replay

An opt-in argument tokenizer landed during the study. For the canonical
numbers, the original training and generation helpers were restored in
an isolated directory from commit `c3f1ec9d774b1ad37f29c8c3908fde100805f288`
with the two stencil model files pinned by the prospective plan. Seed 17
already trained on those helpers and was rescored; seed 83 was retrained
and rescored. The default-off helper variant encoded the same 12,746 train
and 1,146 validation pairs byte for byte. All 48 state tensors matched at
600, 1,200 and 1,800 steps in the seed 83 retraining, and prediction files
matched for both seeds and all three snapshots. This is a replay check,
not two additional seeds. See [the replay record](stencil_replay.json).

## Reproduce

From the experiment directory, generate both suites and mixed data and
the dual / RoPE / RoPE + clock controls as in [MIXED.md](MIXED.md).
The first loop also needs the unslotted pipeline controls named
`strong-rotary-{17,83}` and `mechanism-rclock-{17,83}`, and their
`symbols-*` counterparts. These can be produced using the same
`architecture/run_pair.sh` command with the corresponding tag and model.

```bash
export PYTHON_BIN=python
a=architecture/runs
for seed in 17 83; do
    bash architecture/run_pair.sh mechanism stencil "$seed"
    bash architecture/run_pair.sh symbols stencil "$seed" --symbols 8
done
python architecture/stencil_pipeline.py --out "$a/stencil_pipeline_cpu.json"
python architecture/timing.py --models stencil clock rotary rclock --width 96 \
    --vocab 405 --prompts 64 128 1024 --outputs 32 128 --repeats 7 --out "$a/pilot_timing.json"

for seed in 17 83; do
    out="$a/stencil-combined-$seed"
    bash combined/run.sh stencil "$seed" 128 1800 "$out" --symbols 8
    python architecture/curves.py "$out" --val combined/cache/val.jsonl \
        --out "$a/stencil_curves_$seed.json"
    baseline="$a/rotary-combined-$seed"
    if [[ $seed = 17 ]]; then baseline=combined/runs/symbols-rotary-w128-17; fi
    python architecture/curves.py "$baseline" "$a"/{dual,rclock}-combined-"$seed" \
        --val combined/cache/val.jsonl --out "$a/mixed_curves_$seed.json"
    python architecture/mixed_report.py --val combined/cache/val.jsonl \
        --reference "$a/dual-combined-$seed" --out "$a/stencil_validation_$seed.json" "$out"
done
python architecture/stencil_compare.py --controls "$a" --candidates "$a" \
    --replication --out "$a/stencil_comparison.json"
python architecture/timing.py --models stencil dual rotary rclock --width 128 \
    --vocab 474 --prompts 64 128 1024 --outputs 32 128 --repeats 7 --out "$a/mixed_timing.json"
```

With no additional options, `python architecture/stencil_compare.py`
reanalyzes the published curves and verifies the hashes of both fixed
control reports. The `--replication` switch above allows fresh control
timings; it still checks data hashes, training settings, example counts,
token budgets and the decoding protocol.

