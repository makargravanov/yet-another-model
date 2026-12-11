# Mixed English → Python validation, two seeds

**The ordered address bias helped both architectures.** The dual recurrent
model had a clear edge here over the plain rotary Transformer. Against the
Transformer given the same kind of clock, most of that gap disappeared.
Removing duplicate full-spec repairs left dual ahead by only 3 and 5
prompts out of 768. These are development results on synthetic prompts,
not held-out scores or a general coding model comparison.

## What was measured

- Training: 12,746 rows, 1,800 updates, batch size up to 24, 43,134 examples.
  Seeds 17 and 83 saw 2,236,649 and 2,236,788 target tokens respectively;
  every comparison within a seed used exactly the same examples and targets.
- Same 474-token train-only vocabulary with eight reversible numeral slots,
  no pretraining or task-label inputs. Each greedy generation starts from
  the prompt alone, cap 192 tokens. The bounded evaluator checks all cases.
- Validation: 384 pipeline synthesis, 384 control flow, 378 repair prompts.
  Every repair has a synthesis counterpart with an identical specification,
  solution and probe cases, plus a faulty implementation. These two forms
  are not independent. There are 384 prompts with unfamiliar wording; the
  remaining 762 still test held-out combinations, depth or literals.
- One comparison per seed. The paired columns below mean **seed 17 / 83**,
  not independent observations of twice as many tasks. CPU seconds exclude
  validation, startup, checkpointing and generation. Matching examples and
  weights does not equalize compute. Repeats used a shared CPU machine.

| Model | Parameters | Passes /1,146 | No repair /768 | Wording /384 | Train CPU s |
|---|---:|---:|---:|---:|---:|
| Dual recurrent | 533,642 | 753 / 758 | 474 / 478 | 0 / 0 | 270.81 / 283.71 |
| RoPE | 533,044 | 643 / 635 | 408 / 398 | 0 / 0 | 286.98 / 300.80 |
| RoPE + clock | 533,398 | 737 / 727 | 471 / 473 | 4 / 0 | 294.18 / 308.98 |

The four seed-17 wording successes of RoPE + clock were just two list
tasks (stride 3 then add 4 or 7), duplicated in repair form. Both generated
two extra reversals which cancel. **No model handled novel English reliably.**
On all 1,146 prompts the count of valid Python syntax for dual was only
836 / 829 vs 1,041 / 951 for RoPE + clock. Dual's failures are not just
semantic misses.

Pairing by ID matters. Among non-repair prompts, dual alone passed 70 / 80
that plain RoPE missed; plain RoPE alone passed 4 / 0. Against RoPE + clock
those numbers shrink to 10 / 6 and 7 / 1. Only one dual-only and one
RoPE + clock-only win repeated on the same IDs in both seeds (examples
below). See `paired_validation.json`. These counts are descriptive, not
independent significance tests.

### Learning curves and model selection

Final checkpoints, not the best observed validation checkpoints, define
the comparisons. Intermediate points share the full 1,800-step schedule.

| Model | 600 steps | 1,200 steps | 1,800 steps |
|---|---:|---:|---:|
| Dual | 692 / 693 | 754 / 705 | 753 / 758 |
| RoPE | 409 / 430 | 603 / 598 | 643 / 635 |
| RoPE + clock | 597 / 618 | 717 / 725 | 737 / 727 |

Dual made more progress by step 600 in both seeds, but at step 1,200
RoPE + clock was ahead in seed 83. Within seed 17, the exploratory recurrent
pool ended at 517 (cursor memory), 1 (wide-range clock), 693 (same clock
with auxiliary log terminal-address loss weighted 0.1) and 753 (dual).
The choice of dual was frozen before seed 83 in `mixed_selection.json`.
It had more opportunities for tuning than either individual control; no
subsequent ablation changed that choice.

## Is it really repairing code?

When omitting the faulty function, the model still sees the complete English
specification and the request to fix code. The byte-identity column counts
*original successes* retained without changing a single output byte.

| Model | Original /378 | Without function /378 | Byte-identical successes |
|---|---:|---:|---:|
| Dual | 279 / 280 | 280 / 280 | 279 / 280 |
| RoPE | 235 / 237 | 148 / 153 | 132 / 124 |
| RoPE + clock | 266 / 254 | 272 / 272 | 261 / 253 |

**Every dual success survived removal.** This is evidence for regeneration
from the prompt, not proof of editing skill. Sensitivity to corruption is
also not proof of understanding. See `repair*validation*.json` and the
[matched ablation notes](OBSERVATIONS.md#does-the-model-need-the-buggy-function)
for slot-pinning, reversal and equal-length blanking controls.

## Mechanism checks

- The mean predicted target/source terminal coordinate ratio (ratio of
  means on teacher-forced validation) was 0.250 for the failed wide-range
  clock and 0.814 after terminal loss. Dual was around 0.575 in both seeds
  and still scored better. Matching terminal positions is neither proof of
  correct internal alignment nor a required inference signal. See
  `coordinates_validation.json`.
- Forcing both learned gates at inference to disable the clock gave 0 / 0;
  a fixed 0.5 gave 554 / 607, and disabling the cursor while keeping full
  clock bias gave 451 / 677. These changes intervene on a trained model.
  They **cannot** establish that a separately trained simpler model needs
  the gates. See `gate_validation_*.json`.
- At inference, cyclically relabeling all visible numeric slots by +1 mod 8
  while preserving the original numeral spellings yielded 754 / 757 passes
  for dual (lost 2 / 1; gained 3 / 0), 642 / 640 for RoPE and 741 / 723
  for RoPE + clock. This is robustness to **one** alternate assignment
  of copy slots, not evidence of arithmetic. See `slots_validation_*.json`.

## The two repeatable disagreements with the stronger Transformer

Of the 768 prompts excluding full-spec repairs, these are **all** the
prompts for which one model passed at *both* seeds and the other failed
at *both* seeds.

`synthesis/11b689a7a1801bd6`: *Write solve(x) for a list of integers:
drop the last 6 items, then keep the last 6 items, then use stride 4
starting at index zero, then add 4 to each item, then take absolute values.
Return the total.*

Both dual runs emitted the following function:

```python
def solve(x):
    x = x[:-6]
    x = x[-6:]
    x = x[::4]
    x = [v + 4 for v in x]
    x = [abs(v) for v in x]
    return sum(x)
```

Both RoPE + clock runs repeated `x = x[::4]` instead of adding four;
seed 17 also repeated the absolute value step. With the list 0 through
11 inclusive, both would return 0 instead of 12.

`synthesis/ed00578394303201`: *Write solve(x) for an integer: add 3,
then subtract 4, then increase it by 1, then subtract it from 4, then
floor divide by 7, then take the smaller of it and 5. Return the result.*

Both dual runs emitted:

```python
def solve(x):
    x = x + 3
    x = x - 4
    x = x - 1
    x = 4 - x
    x = x // 7
    x = min(x, 5)
    return x
```

Both RoPE + clock runs correctly used `x = x + 1` on the third assignment.
With input 5, dual would return 0 instead of −1.

## Cost at the same token count

Random token IDs shared across models, no sampling or stop condition,
single CPU thread, batch one. Median CPU milliseconds over seven trials
with 64 prompt tokens and 128 additional tokens; widths and vocabulary
as trained. Cache and encoded prompt include distinct live tensor storage,
not weights, temporary allocations or process memory.

| Model | Encode, ms | Decode, ms | Encoded bytes | Decoder cache bytes |
|---|---:|---:|---:|---:|
| Dual | 1.96 | 62.42 | 66,880 | 1,284 |
| RoPE | 1.39 | 63.72 | 135,232 | 180,224 |
| RoPE + clock | 1.43 | 69.96 | 135,488 | 180,228 |
| Paced | 1.89 | 49.29 | 66,368 | 1,028 |

The most visible difference is **decoder cache size**, not latency. Dual
retains a source-length attention vector. Its state is bounded in the
length of the *generated* sequence but not of the prompt. With a 1,024-token
prompt it takes 81.2 ms to decode vs plain RoPE's 75.6 ms. Both recurrent
reads are dense. Results in `mixed_timing.json` apply to these CPU kernels,
not an optimized GPU implementation or a bound on end-to-end speed.

## Reproduce the mixed validation runs

Use Python 3.12 and a CPU PyTorch environment (here 2.8). From the
directory containing `architecture/`, choose fresh output paths. The
example below names the runs as in the result files. Commands are
sequential; they do not call the held-out scorer.

```bash
set -euo pipefail
export PYTHON_BIN=python
python -m benchmark.generate
python -m benchmark.rich
for split in train val; do
    python external/prepare_repair.py "benchmark/data/$split.jsonl" \
        "external/cache/repair-$split.jsonl"
done
python combined/prepare.py
v=combined/cache/val.jsonl
a=architecture/runs
c=combined/runs
mkdir -p "$a" "$c"
for model in memory clock rotary; do
    bash combined/run.sh "$model" 17 128 1800 "$c/symbols-$model-w128-17" --symbols 8
done
bash combined/run.sh dual 17 128 1800 "$a/dual-combined-17" --symbols 8
bash combined/run.sh clock 17 128 1800 "$a/endpoint-combined-17" \
    --symbols 8 --address-loss 0.1
python architecture/choose_recurrent.py --val "$v" --out "$a/selection.json" \
    "$c"/symbols-{memory,clock}-w128-17 "$a"/{dual,endpoint}-combined-17
# The frozen choice was dual; keep it fixed even if numerical differences
# affect this reproduction. Seed 83 repeats the selected comparison.
bash combined/run.sh rclock 17 128 1800 "$a/rclock-combined-17" --symbols 8
for model in dual rotary rclock; do
    bash combined/run.sh "$model" 83 128 1800 "$a/$model-combined-83" --symbols 8
done
for seed in 17 83; do
    baseline="$a/rotary-combined-$seed"
    if [[ $seed = 17 ]]; then baseline="$c/symbols-rotary-w128-17"; fi
    candidates=("$a"/{dual,rclock}-combined-"$seed")
    python architecture/mixed_report.py --val "$v" --out "$a/summary-$seed.json" \
        --reference "$baseline" "${candidates[@]}"
    python architecture/curves.py --val "$v" --out "$a/curves-$seed.json" \
        "$baseline" "${candidates[@]}"
    python architecture/coordinates.py --val "$v" --out "$a/coords-$seed.json" \
        "${candidates[@]}"
    python architecture/gate_probe.py --val "$v" --out "$a/gates-$seed.json" \
        "$a/dual-combined-$seed"
    for probe in slot repair; do
        python "architecture/${probe}_probe.py" --val "$v" \
            --out "$a/$probe-$seed.json" "$baseline" "${candidates[@]}"
    done
    # Follow-up ablation, not in the selection pool.
    bash combined/run.sh paced "$seed" 128 1800 "$a/paced-combined-$seed" --symbols 8
    python architecture/mixed_report.py --val "$v" --out "$a/ablation-$seed.json" \
        --reference "$a/dual-combined-$seed" "$a/paced-combined-$seed"
done
python architecture/paired.py --val "$v" --out "$a/paired.json" \
    "$c/symbols-rotary-w128-17" "$a"/{dual,rclock}-combined-{17,83} "$a/rotary-combined-83"
python architecture/timing.py --models dual paced rotary rclock --width 128 --vocab 474 \
    --prompts 64 128 1024 --outputs 32 128 --repeats 7 --out "$a/timing.json"
```

`mixed_validation_*.json` includes the shortest paired disagreements by
prompt length, with ID tie-break. `mixed_curves_*.json` records fixed-step
scores and measured costs. Seed 17 also includes three exploratory runs:
to reproduce those rows pass `"$c"/symbols-{memory,clock}-w128-17` and
`"$a/endpoint-combined-17"` as additional candidate paths to
`mixed_report.py` and `curves.py`. The intervention tools store raw output
and case verdicts locally, not in version control. The smaller published
JSON reports contain counts and fingerprints, not model weights.
