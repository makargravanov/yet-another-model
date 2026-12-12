# Frozen compatibility selector, development only

Model frozen **before evaluating any new scores**. Existing repo baseline
was known: first-choice TF-IDF 45/128 internal broad validation and 2/16
MBPP development, oracle-at-5 62 and 3. No official tests are part of
this experiment. Reuse 2,707 strict training functions; no generator
checkpoint or new generated program is involved.

- Seed 17, four training-document folds to construct the calibration
  scores. For each training prompt, consider its own verified positive
  plus 10 top same-arity TF-IDF candidates other than itself (or fewer if
  needed). Retain finite-case positives and definite wrong-answer or
  runtime negatives only. Never assign a label to rejected/limited cases.
  Strip out all cases and metadata from deployed candidate profiles.
- Two 48-dimensional feature bags: public prompt and normalized program
  AST. Learn a cosine compatibility via 60 full-batch pairwise updates.
  Use only non-self candidates and cross-fit compatibility scores in the
  second-stage paired logistic calibration. Fit lexical-only and
  compatibility-only controls, with no external tuning. The final scorer
  is trained once on all eligible train queries. Total primary parameters:
  275,107, plus a nonparametric retrieval index.
- Same candidate IDs, scores and order as natural_mix.retrieval.
  **Primary**: compare the top-ranked result of the combined calibration
  over the top 10 against the first TF-IDF result. Secondary: restrict
  to top 5, plus both ablations. Earliest TF-IDF position breaks ties.
  Copy the selected training function verbatim; no edits or signature
  normalization. Count a missing same-arity candidate as a failure.
- Main evaluation is broad validation (128); MBPP development (16) is
  a secondary transfer diagnostic. Freeze all choices from prompts only
  before checking references. Reject train/validation ID, normalized body
  or normalized prompt collisions. Do not retry failed candidates.
  Score using the bounded AST interpreter. Record gains, losses and the
  oracle count of prompts with **any** passing candidate in the pool.
  This oracle has access to development answers and is not deployable.
- CPU timings include index build, per-query retrieval, scoring and fit
  separately. A pass in this domain is *selection*, not code synthesis.

## Pins

- Train: ba5f26861af6592075e8137a5d9ca25e18b8561ed68b5a972b9a6be6e1da18ed
- Pairs: d28a730e02a7f1e2a4b97c4afc0c9664014ead1e61ace871ba13db267d3e7f6c
- Checkpoint: 62aefa5a3d1a6b39750d33945a4b7f124a52c2a50fe3aa3eec3f1795d7f6b95d
- Broad validation: ae12fbbb3fc30063f9ec77c0c67354024d6cdc53c25441db55a207774a22209f
- MBPP development: 8b50923854874caa033af8719807ff623c2e0f908010f89611f104356f9acb04

