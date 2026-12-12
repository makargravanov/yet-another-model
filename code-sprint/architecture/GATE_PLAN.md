# Prospective synthetic gate check

This is a fixed exploratory experiment on existing pipeline validation IDs.
It follows the failure of both stencil variants when the neutral block
moves inside the prompt. No external, MBPP, or hidden test data.

## Single change
Keep the ordinary width-96 stencil and its linear distance penalty on
the first read. On the second read use

    a_local = softmax(score - penalty)
    a_global = softmax(score)
    g = sigmoid(w @ hidden + b)
    read = lerp(a_local, a_global, g) @ values

Use the same validity mask on both branches. The per-token scalar gate
sees decoder hidden features before the second read. Initialize w and b
to zero (g=0.5). Same cold-start tensors otherwise. No extra attention
head, K/V projection, query-key product, value product or decoding cache.
One extra softmax, interpolation and linear scalar projection per token.
Parameter count 306,415 vs 306,318 (+97; 0.032%).

## Fixed comparison and decision
- Final steps only. Seeds 17 and 83, separately trained sequentially
  in one thread, same 1,200 updates, batch 24, 8 numeric slots,
  lexical tokenizer, no argument slots, pretraining, auxiliary loss,
  inferred anchor, prompt jitter or augmentation. Identical ordinary
  stencil, plain RoPE and clocked RoPE controls from the pipeline pilot.
- Greedy full functions, batch 48, cap 192 and guarded functional scoring
  as before. Primary is the unchanged randomized **mid32** condition of
  ANCHOR_PLAN.md on all 384 validation examples. Also clean prompts,
  their 96 unfamiliar-wording cases, prefix32, and the 96 matched familiar
  and reordered controls. Bind numeric slots on the actual visible text.
- A candidate merits further study **only if both seeds** improve by at
  least 20 passes on mid32 relative to ordinary stencil, with at most
  10 fewer clean passes on each seed. Do not select a checkpoint/seed
  or change the architecture based on these results.
- Record paired changes, CPU, exact, syntax and generation counts. For
  mechanism diagnostics, replay the gate learned during free generation
  on clean and mid32, record its mean and fractions below 0.1 and above
  0.9 over active tokens. Force the trained gate to 0 or 1 separately,
  without retraining, solely to diagnose dependency on each read.
- Clean training split SHA256:
  cd4ab10ae75060a9d2822f84612c05612baedd97bf899f864bdc945b52c6ad68
- Validation split SHA256:
  a074414334dde5e61457fe810fe11f4bc18e5debe6894174a6956193b3c9b4ed

