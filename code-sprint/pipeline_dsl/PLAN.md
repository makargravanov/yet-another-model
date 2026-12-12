# Does an executable operation language preserve compositional coding?

The original pipeline-v1 dataset has 4,096 training tasks and two fixed
384-task splits. It specifies a sequence of typed operations in English;
the validation and test partitions separate unseen neighboring operations,
deeper programs, new literal values, and new wording. No real-code transfer
is claimed. These synthetic splits already exist; do not use them to update
the earlier closed English-to-Python comparison.

Compare four outputs per seed (17 and 83): Stencil and RoPE with direct
Python, and both backbones with typed compact instruction output. Given
the same prompts, batch budget, width 128, vocabulary fit to a train-only
union, 1,200 one-thread CPU updates and eight reversible input number
slots. Exposures differ by target length. Use greedy, one output, no
borrowed code or execution-based candidate selection. Validate the output
grammar with an operation whitelist; the deterministic compiler can't see
expected values or other tests. Judge the resulting standalone Python
under the same guard. Report CPU and token budgets, and both split-level
counts with four separate challenge groups. Reuse the two seed pairs with
no architecture tuning or larger models based on results.
