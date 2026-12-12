# Lossless hybrid lexical tokens: a modest internal gain, no MBPP gains

At the same 1,024 token vocabulary and 603,366 weights, replace a small
part of whole-word IDs with learned within-identifier pieces when an
identifier has no whole-word token. UTF-8 bytes and numeral/argument
bindings still round trip. Train-only fit, 152 ranked merge rules (some
reuse existing whole-token vocabulary entries). Static encoded target
length decreases from 799,373 to 766,033 for one mixed training epoch
and from 8,380 to 7,710 on OCI development; no extra parameters.

| Tokenizer | OCI dev /128 | MBPP dev /16 | Synthetic dev /1146 | Train CPU s |
|---|---:|---:|---:|---:|
| Lexemes and bytes | 17 | 0 | 682 | 267.84 |
| Lexemes, pieces and bytes | 19 | 0 | 740 | 266.41 |

Both are Stencil width128, seed17, same examples and updates, not identical
token exposure or length buckets. The training speed is essentially the
same in this one run. This does not support a new claim of robust English
transfer or independent human coding accuracy.
See [token counts](token-counts.json) and [run results](hybrid-validation.json).
