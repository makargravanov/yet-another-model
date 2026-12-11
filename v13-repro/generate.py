"""One text input for prose, Russian QA or code; no task dispatch."""
import argparse
import torch
from corpus import Vocabulary
from experiment import complete
from models import build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("prompt")
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()
    if not args.prompt or args.count < 1:
        parser.error("provide a nonempty prompt and positive count")
    torch.set_num_threads(1)
    checkpoint = torch.load(args.checkpoint, weights_only=True)
    vocab = Vocabulary([])
    vocab.chars = checkpoint["vocab"]
    vocab.ids = {c: i for i, c in enumerate(vocab.chars)}
    model = build(checkpoint["kind"], len(vocab.chars))
    model.load_state_dict(checkpoint["weights"])
    print(complete(model.eval(), checkpoint["kind"], vocab, args.prompt, args.count, args.temperature))


if __name__ == "__main__":
    main()
