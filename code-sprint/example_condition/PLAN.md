# A distinct programming task with one or two public I/O examples

This development-only experiment is not the final MBPP test and not
comparable against an unassisted model scored on every original probe.
For each train or development task, select two visible I/O pairs from
its own cases (one when up to four total), chosen by fixed hash seed on
ID independent of outputs or performance. The guard checks only the
remaining private cases, with every occurrence of a visible input
removed. That extra disjoint check removed one repeated private OCI
input; prompt and training input bytes did not change.
Both conditions are scored on the same hidden cases (1,023 for the
128 OCI tasks; 32 for the 16 MBPP-dev tasks).

Neural: same strict expanded 2,707 natural training tasks, targets,
1,024-token training vocabulary, 70% mixture fit and paired sequences;
same seed17, width128 and 1,800 updates, changing only visible examples
appended to natural task prompts. Report Stencil and RoPE with examples,
same new model without examples, and the original no-example model,
all scored on the same private probes. An example in the prompt may
contain useful semantics not stated in English. Cases are never used
by the decoder except as those declared visible examples; hidden probes
aren't separately exposed. Target and source token throughput differs.

Non-generative baseline: compare TF-IDF top1, frozen 275k learned rank
top1, and rank order plus a guard check on **visible** I/O examples only.
Return the first compatible existing training function in top10, or the
ranked top1 if none fits. Do not repair, rerank or select on the private
probes. This practical test-assisted selection is a different task from
fully free natural-language synthesis.
