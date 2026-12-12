"""Train paired conditional code generators under equal example budgets."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch
from torch.nn import functional as F

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from architecture.common import (batch, continuation_batches, encode_pair, fingerprint,
                                 rows, shuffled_batches)
from architecture.lex import PAD, Vocabulary
from architecture.models import build, parameter_count
from architecture.perturb import SourceVariations


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True)
    p.add_argument("--vocab-train", help="Alternate train split for the shared tokenizer only")
    p.add_argument("--val", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", choices=["memory", "nocursor", "clock", "diagonal", "paced", "dual", "dual-recursive", "stencil", "transformer", "rotary", "rclock"], required=True)
    p.add_argument("--init", choices=["random", "lexical", "shuffled"], default="random")
    p.add_argument("--width", type=int, default=96, help="Recurrent width defining paired budget")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--pretrain", help="JSONL of {text}; included in tokenizer even if presteps=0")
    p.add_argument("--presteps", type=int, default=0)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--address-loss", type=float, default=0.0,
                   help="Train-only mean squared difference of log terminal addresses")
    p.add_argument("--move-header", type=float, default=0.0,
                   help="Train-only probability of moving an initial signature clause to the end")
    p.add_argument("--byte-rate", type=float, default=0.0,
                   help="Train-only probability of decomposing a prompt word into UTF-8 bytes")
    p.add_argument("--symbols", type=int, default=0, help="Local reversible numeral slots (0=off)")
    p.add_argument("--arg-slots", type=int, default=0,
                   help="Reversible positional slots for explicit argument names")
    p.add_argument("--arg-control", action="store_true",
                   help="Reserve argument slots but never bind them (matched parameters)")
    p.add_argument("--tokenizer", choices=["lexical", "hybrid"], default="lexical")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--val-every", type=int, default=250)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--snapshots", type=int, nargs="*", default=[])
    p.add_argument("--recover", action="store_true",
                   help="Atomically checkpoint single-phase CPU training at logged steps")
    p.add_argument("--pause-after", type=int, default=0,
                   help="Optional exact pause at this step, then resume with --recover")
    args = p.parse_args()
    if args.recover and (args.presteps or args.init!="random"):
        p.error("--recover supports one paired phase with random initialization")
    if args.pause_after and (not args.recover or not 1<=args.pause_after<args.steps
                             or args.pause_after%args.log_every):
        p.error("--pause-after needs --recover and a nonfinal logged step")
    if args.arg_control and not args.arg_slots:
        p.error("--arg-control requires --arg-slots")
    if args.address_loss < 0 or (args.address_loss and args.model not in (
            "clock", "paced", "dual", "dual-recursive", "stencil", "rclock")):
        p.error("--address-loss must be nonnegative and requires learned clock rates")
    if args.presteps and not args.pretrain:
        p.error("--presteps requires --pretrain")
    if min(args.threads, args.steps, args.batch, args.val_every, args.log_every) < 1:
        p.error("Positive threads, steps, batch, val-every and log-every are required")
    if args.presteps < 0:
        p.error("Presteps cannot be negative")
    return args


@torch.inference_mode()
def validate(model, batches):
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    for prompts, codes in batches:
        y = codes[:, 1:]
        valid = y.ne(PAD)
        pred = model(prompts, codes[:, :-1])
        total_loss += F.cross_entropy(pred.flatten(0, 1), y.flatten(), ignore_index=PAD,
                                      reduction="sum").item()
        correct += ((pred.argmax(-1) == y) & valid).sum().item()
        count += valid.sum().item()
    model.train()
    return {"val_nll": total_loss / count, "val_token_acc": correct / count}


def lr_multiplier(step, steps):
    warmup = min(50, max(1, steps // 10))
    if step <= warmup:
        return step / warmup
    ratio = (step - warmup) / max(1, steps - warmup)
    return 0.25 + 0.75 * 0.5 * (1 + math.cos(math.pi * ratio))


def terminal(addresses, tokens):
    """Last unpadded position. Only used for a loss or teacher-forced diagnostics."""
    indices = tokens.ne(PAD).sum(dim=1, keepdim=True) - 1
    return addresses.gather(1, indices).squeeze(1)


def learn(model, optimizer, prompts, codes, lr, address_weight=0.0):
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    y = codes[:, 1:]
    if address_weight:
        logits, source, target = model(prompts, codes[:, :-1], addresses=True)
        # Gold lengths never enter the attention bias or decoder. Use them
        # only to identify the final supervised prefix for this auxiliary loss.
        gap = terminal(source, prompts).log() - terminal(target, y).log()
        mismatch = gap.square().mean()
    else:
        logits = model(prompts, codes[:, :-1])
        mismatch = None
    loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=PAD)
    total = loss if mismatch is None else loss + address_weight * mismatch
    total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.item(), y.ne(PAD).sum().item(), 0.0 if mismatch is None else mismatch.item()


def main(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    run = Path(args.out)
    run.mkdir(parents=True, exist_ok=True)
    recovering = getattr(args,"recover",False)
    pause_after = getattr(args,"pause_after",0)
    if (run / "events.jsonl").exists() and not recovering:
        raise FileExistsError(f"Won't overwrite {run}: choose a new --out")
    started = time.monotonic()

    def emit(**info):
        line = {"wall_sec": round(time.monotonic() - started, 4), **info}
        with (run / "events.jsonl").open("a", encoding="utf-8") as file:
            print(json.dumps(line), file=file)
        print(json.dumps(line), flush=True)

    train, val = rows(args.train), rows(args.val)
    if not train or not val:
        raise ValueError("Empty split")
    if any(row.get("split", "train") != "train" for row in train):
        raise ValueError("Training data includes non-train rows")
    if any(row.get("split", "val") not in ("val", "validation", "dev") for row in val):
        raise ValueError("Use a validation split, not test, for optimization")
    corpus = rows(args.pretrain) if args.pretrain else []
    lex_rows = rows(args.vocab_train) if args.vocab_train else train
    if not lex_rows or any(row.get("split", "train") != "train" for row in lex_rows):
        raise ValueError("Vocabulary data must be a non-empty train split")
    texts = [row[k] for row in lex_rows for k in ("prompt", "code")]
    vocab_cls = Vocabulary
    if args.tokenizer == "hybrid":
        from architecture.hybrid import HybridVocabulary
        vocab_cls = HybridVocabulary
    vocab = vocab_cls.fit(texts + [row["text"] for row in corpus], args.max_tokens, symbols=args.symbols, arg_slots=args.arg_slots,
                           arg_control=args.arg_control)
    model = build(args.model, len(vocab.tokens), args.width, args.dropout)
    if parameter_count(model) > 10_000_000:
        raise ValueError("Model exceeds the experiment's 10M limit")
    init_stats = None
    if args.init != "random":
        from prior.lexical import initialize
        init_stats = initialize(model.embedding, vocab, train, args.init)
    config = dict(vars(args), params=parameter_count(model), embedding=list(model.embedding.weight.shape),
                  train_n=len(train), val_n=len(val), init_stats=init_stats, torch=str(torch.__version__),
                  fingerprints={k: fingerprint(v) for k, v in
                                (("train", args.train), ("val", args.val),
                                 ("corpus", args.pretrain), ("vocab_train", args.vocab_train)) if v})
    config.pop("recover",None)
    config.pop("pause_after",None)
    config_path=run/"config.json"
    recover=None
    restored=None
    if recovering:
        from architecture.recovery import Recovery,engine_id
        config["recovery_engine_sha256"]=engine_id()
        recover=Recovery(run,config)
        if config_path.is_file():
            if json.loads(config_path.read_text())!=config:
                raise ValueError(f"{run}: refuse recovery with changed code, data or arguments")
            restored=recover.load()
            completed=restored["step"] if restored else 0
            recover.trim_events(completed)
            if completed==args.steps:
                if not (run/"last.pt").is_file():
                    raise ValueError("Missing complete inference checkpoint")
                return
            emit(event="resume",step=completed)
        else:
            config_path.write_text(json.dumps(config,indent=2)+"\n")
            emit(event="start",**config)
    else:
        config_path.write_text(json.dumps(config,indent=2)+"\n")
        emit(event="start",**config)

    def save(name, meta):
        state = {"config": config, "tokens": vocab.tokens,
                 "state_dict": model.state_dict(), "meta": meta}
        path = run / f"{name}.pt"
        if args.tokenizer == "hybrid":
            state["merges"] = vocab.merges
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)

    pairs = [encode_pair(vocab, r) for r in train]
    validation = [encode_pair(vocab, r) for r in val]
    val_batches = [batch(validation[i:i + args.batch]) for i in range(0, len(val), args.batch)]
    phases = []
    if args.presteps:
        phases.append(("pretrain", args.presteps, continuation_batches(
            vocab, corpus, args.batch, random.Random(args.seed + 113))))
    perturb = None
    if args.move_header or args.byte_rate:
        perturb = SourceVariations(vocab, args.seed, args.move_header, args.byte_rate)
    train_stream = shuffled_batches(pairs, args.batch, random.Random(args.seed), perturb)
    phases.append(("train", args.steps, train_stream))
    total_cpu = total_wall = 0.0
    for phase, steps, stream in phases:
        # Restart Adam moments, LR schedule and dropout seed at the paired fine-tune boundary.
        torch.manual_seed(args.seed + (phase == "pretrain"))
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        running = seen = tokens = block = source_tokens = mismatch = 0
        best = math.inf
        start=0
        if restored is not None:
            start=restored["step"]
            model.load_state_dict(restored["model"])
            opt.load_state_dict(restored["optimizer"])
            # Sampler and perturbation RNGs restart from their initial seeds.
            # Replay only CPU batch construction, not forward/backward updates.
            for _ in range(start):
                next(stream)
            torch.set_rng_state(restored["torch_rng"])
            seen,tokens,source_tokens,total_wall,total_cpu=restored["counters"]
            best=restored["best"]
        for step in range(start+1, steps+1):
            t0, c0 = time.monotonic(), time.process_time()
            x, y = next(stream)
            lr = args.lr * lr_multiplier(step, steps)
            address_weight = args.address_loss if phase == "train" else 0.0
            loss, count, gap = learn(model, opt, x, y, lr, address_weight)
            mismatch += gap
            total_wall += time.monotonic() - t0
            total_cpu += time.process_time() - c0
            tokens += count
            source_tokens += x.ne(PAD).sum().item()
            seen += x.size(0)
            running += loss
            block += 1
            should_validate = phase == "train" and (step % args.val_every == 0 or step == steps)
            if step % args.log_every and not should_validate and step != steps and step not in args.snapshots:
                continue
            meta = dict(event=phase, step=step, examples=seen, target_tokens=tokens,
                        lr=lr, train_nll=running / block, train_wall_sec=round(total_wall, 4),
                        train_cpu_sec=round(total_cpu, 4))
            meta["source_tokens"] = source_tokens
            if phase == "train" and perturb is not None:
                meta.update(moved_headers=perturb.moved, byte_words=perturb.decomposed)
            if address_weight:
                meta["train_address_mse"] = mismatch / block
            running = block = mismatch = 0
            if should_validate:
                meta.update(validate(model, val_batches))
                if meta["val_nll"] < best:
                    best = meta["val_nll"]
                    save("best", meta)
                save("last", meta)
            if phase == "train" and step in args.snapshots:
                save(f"step-{step}", meta)
            if phase == "pretrain" and step == steps:
                save("pretrained", meta)
            emit(**meta)
            if recover is not None:
                recover.save(step,model,opt,(seen,tokens,source_tokens,total_wall,total_cpu),best)
                if step==pause_after:
                    return


if __name__ == "__main__":
    main(arguments())
