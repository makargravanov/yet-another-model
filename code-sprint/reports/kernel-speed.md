# Preliminary kernel latency, not coding performance

One CPU thread, batch one, width budget 96, vocabulary size 512, random (not
trained) weights and tokens, median of five warm runs. Both models cache decode
state and decode a fixed number of tokens including argmax. CPU wall time only;
no lexical splitting, text formatting, model load or test execution. Other jobs
were active. This measures these Python/PyTorch implementations, not all
Transformer or recurrent architectures.

For 128 output tokens, the recurrent decoder was a little faster here (about
43–53 ms vs 46–54 ms), but its prompt encoder was slower. E.g. at 1024 prompt
tokens the full encoder+decoder was about 75.5 ms vs 72.3 ms. No end-to-end
latency win established. At that length, live incremental output cache storage
was 4,864 vs 131,072 bytes; encoded prompt storage was 787,840 vs 1,049,600
bytes. These are tensor storage sizes, not entire process memory or activations.

See [raw results](kernel-speed.json) and repeat with
python reports/speed.py. Code quality and total inference time must be measured
on the same real prompts before recommending the model.
