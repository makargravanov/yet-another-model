# The name-spelling part is separable from choosing an algorithm

Same RoPE+clock model (326,234 trainable parameters), vocabulary, seed and
1,800 updates on the 20% MBPP mixture. Both allocate the four formal-name
embeddings; the control never binds them. Exactly 43,134 examples,
2,329,207 target tokens, and 3,441,385 source tokens in each arm.
Train CPU seconds 247.23 bound vs 247.31 unbound.

| Validation input | Outcome | Bound names | Matched control |
|---|---|---:|---:|
| Original mixed synthetic | Functional | 647/1146 | 675/1146 |
| Fresh-name subset, mixed synthetic | Functional | 332/544 | 28/544 |
| Fresh-name subset, mixed synthetic | Exact formal names | 411/544 | 0/544 |
| Fresh-name subset, mixed synthetic | Both | 332/544 | 0/544 |
| Original MBPP | Functional | 1/16 | 0/16 |
| Fresh-name subset, MBPP | Functional | 1/11 | 0/11 |
| Fresh-name subset, MBPP | Exact formal names | 7/11 | 0/11 |

The sole MBPP-dev success: split a string into characters. Input
`"word"` gives `["w", "o", "r", "d"]`, although the generated loop uses
`[item[-1] for item in word]` rather than the canonical
`[char for char in word]`. Python iterates strings one character at a time,
so these two expressions have the same behavior on strings.
This is one seed and a tiny development slice, not a held-out coding win.

The strong exact-identifier improvement is expected from the reversible
representation. It does not show semantic understanding of the chosen name.
The functional result under unfamiliar names also improves, but there is a
cost on the ordinary synthetic set and no evidence here of a broad algorithm
gain. Both arms ran the same frozen prompt perturbations and original cases.
See [checksummed metrics](arg-slots-validation.json).
