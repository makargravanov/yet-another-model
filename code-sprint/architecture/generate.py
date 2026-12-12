"""Generate full definitions greedily from only id and prompt (no unit tests)."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn.utils.rnn import pad_sequence

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.common import encode_source, fingerprint, rows
from architecture.lex import PAD, BOS, EOS, Vocabulary
from architecture.models import build


def load(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    vocab_args = (checkpoint["tokens"], config.get("symbols", 0), config.get("arg_slots", 0),
                  config.get("arg_control", False))
    if config.get("tokenizer","lexical") == "hybrid":
        from architecture.hybrid import HybridVocabulary
        vocab = HybridVocabulary(*vocab_args, merges=checkpoint["merges"])
    else:
        vocab = Vocabulary(*vocab_args)
    model = build(config["model"], len(vocab.tokens), config["width"])
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), vocab, checkpoint["meta"]


@torch.inference_mode()
def greedy(model, prompts, max_new_tokens):
    memory = model.encode(prompts)
    token = prompts.new_full((len(prompts), 1), BOS)
    finished = torch.zeros_like(token, dtype=torch.bool)
    state, generated = None, []
    for _ in range(max_new_tokens):
        logits, state = model.decode(memory, token, state)
        logits[..., :EOS] = -torch.inf  # Suppress only BOS and padding.
        token = logits.argmax(dim=-1).masked_fill(finished, EOS)
        generated.append(token)
        finished |= token.eq(EOS)
        if finished.all():
            break
    return torch.cat(generated, dim=1).tolist()


def generate(model, vocab, inputs, batch_size=48, max_new_tokens=192):
    predictions, capped, count = [], 0, 0
    for start in range(0, len(inputs), batch_size):
        batch = inputs[start:start + batch_size]
        bindings = [vocab.bindings(row["prompt"]) for row in batch]
        x = pad_sequence([encode_source(vocab, row["prompt"], bind) for row, bind in zip(batch, bindings)],
                         batch_first=True, padding_value=PAD)
        if x.size(1) > 2048:
            raise ValueError("A prompt exceeds the paired 2048-token context")
        for sample, bind, ids in zip(batch, bindings, greedy(model, x, max_new_tokens)):
            if EOS not in ids:
                capped += 1
            count += ids.index(EOS) + 1 if EOS in ids else len(ids)
            predictions.append({"id": sample["id"], "code": vocab.decode(ids, bind)})
    return predictions, dict(capped=capped, generated_tokens=count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    args = parser.parse_args()
    if min(args.threads, args.batch, args.max_new_tokens) < 1 or args.max_new_tokens > 2048:
        parser.error("Use positive threads, batch and max-new-tokens (<= 2048)")
    torch.set_num_threads(args.threads)
    model, vocab, meta = load(args.checkpoint)
    inputs = [{"id": r["id"], "prompt": r["prompt"]} for r in rows(args.input)]
    start, cpu = time.monotonic(), time.process_time()
    predictions, stats = generate(model, vocab, inputs, args.batch, args.max_new_tokens)
    stats.update(wall_sec=time.monotonic() - start, cpu_sec=time.process_time() - cpu,
                 examples=len(predictions), step=meta["step"], threads=args.threads, batch=args.batch,
                 max_new_tokens=args.max_new_tokens, input_sha256=fingerprint(args.input),
                 checkpoint_sha256=fingerprint(args.checkpoint))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for pred in predictions:
            print(json.dumps(pred), file=file)
    path.with_suffix(path.suffix + ".metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
