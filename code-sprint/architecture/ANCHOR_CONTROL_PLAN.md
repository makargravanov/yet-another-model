# Paired rotary controls for the inferred signature anchor

Post-hoc control extension, fixed before scoring the rotary checkpoints.
Use the same width-128 **budget** (88 rotation channels per token, 4 heads)
and the existing 1,800-step seeds 17 and 83 of RoPE and RoPE + clock.
No selection, retraining or held-out data. Follow ANCHOR_PLAN.md on the
same validation IDs, cases, generated answer cap, complete-input bindings,
exact same prompt perturbations and inferred displacement d.

The unaltered model must reproduce clean predictions exactly. For the
anchored version, recenter the cross-attention phase by applying R(-d) to
each source key in the cached decoder cross-attention tape. No values,
prompt/target tokens, source-source relative phases or weights change.
For the hybrid use this phase shift **and** the same source-clock offset
as stencil. No optimization over interventions.

Primary: randomized +32 tokens before. Report clean, +16/+128 before,
same 32 tokens after or mid-task, unfamiliar English prefix, fixed +32
prefix, and the 96 matched familiar vs signature-last controls as well.
None of these is a measure of natural unrestricted code generation.

