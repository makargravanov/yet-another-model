"""Train only on the predetermined 2,707 functions and their verified comparisons."""
import hashlib
import json
import time

import torch

from benchmark.evaluate import read_jsonl
from .features import Code, Prompt, FEATURES, lexical
from .index import CACHE, HERE, K, TRAIN_SHA, digest, public, training
from .model import calibrate, fit_encoder, pack, vocabulary

SEED, FOLDS = 17, 4
PAIR_SHA = "d28a730e02a7f1e2a4b97c4afc0c9664014ead1e61ace871ba13db267d3e7f6c"


def pair_tensors(records, labels, prompts, programs):
    ids = {uid:i for i,uid in enumerate(records)}
    neighbors = torch.zeros((len(ids), K+1), dtype=torch.long)
    result = torch.full((len(ids), K+1), -1, dtype=torch.int8)
    features = torch.zeros((len(ids), K, len(FEATURES)))
    for uid, i in ids.items():
        neighbors[i, 0], result[i, 0] = i, 1
        for j, candidate in enumerate(labels[uid]["candidates"], 1):
            t = ids[candidate["id"]]
            if t == i:
                raise ValueError("A self-match entered the calibration pool")
            neighbors[i, j] = t
            label = candidate["label"]
            if label is not None:
                if label == 0 and candidate["status"] not in ("wrong", "runtime"):
                    raise ValueError("Unverified negative")
                if label == 1 and candidate["status"] != "pass":
                    raise ValueError("Unverified positive")
                result[i,j] = label
            features[i,j-1] = torch.tensor(lexical(prompts[i], prompts[t], programs[t], candidate))
    return neighbors, result, features


def folds(records):
    # Keep each query's own held-back cases out of its calibration embedding fit.
    return torch.tensor([int(hashlib.sha256(uid.encode()).hexdigest()[:8], 16) % FOLDS
                         for uid in records])


def main(seed=SEED, folder=CACHE):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    start = time.process_time()
    path = CACHE / "pairs.jsonl"
    if digest(path) != PAIR_SHA:
        raise ValueError("Unexpected pair labels; run retrieval_rank.mine on the pinned corpus")
    records, labels = public(training()), read_jsonl(path)
    if records.keys() != labels.keys():
        raise ValueError("Mismatch between training prompts and comparisons")
    prompts = [Prompt(r["prompt"]) for r in records.values()]
    programs = [Code(r["code"]) for r in records.values()]
    qf, kf = [p.features() for p in prompts], [p.features for p in programs]
    qv, kv = vocabulary(qf, 4800), vocabulary(kf, 3200)
    config = dict(width=48, steps=60, q_size=len(qv)+1, k_size=len(kv)+1)
    packed = pack(qf, qv), pack(kf, kv)
    candidates, answers, lexical_signals = pair_tensors(records, labels, prompts, programs)
    group = folds(records)
    selected = torch.ones(len(group), dtype=torch.bool)
    oof = torch.zeros(lexical_signals.shape[:2])
    preparation = time.process_time()-start
    print("prepared", config, round(preparation, 3), flush=True)
    for i in range(FOLDS):
        torch.manual_seed(seed+1+i)
        held = group == i
        part = fit_encoder(packed, candidates, answers, config, ~held)
        with torch.no_grad():
            oof[held] = part(*packed, candidates)[held, 1:]
        print("held query fold", i, held.sum().item(), round(time.process_time()-start, 3), flush=True)
    # No self-positives in calibration: they would give a trivial exact prompt match.
    features = torch.cat((lexical_signals, oof.unsqueeze(-1)), dim=-1)
    targets = answers[:, 1:]
    rank_weights = calibrate(features, targets, selected)
    text_weights = calibrate(lexical_signals, targets, selected)
    calibration = time.process_time()-start-preparation
    torch.manual_seed(seed)
    model = fit_encoder(packed, candidates, answers, config, selected)
    elapsed = time.process_time()-start
    params = sum(p.numel() for p in model.parameters()) + rank_weights.numel()
    if not params < 600_000 or not torch.isfinite(rank_weights).all():
        raise ValueError("Invalid rank model")
    folder.mkdir(exist_ok=True, parents=True)
    output = folder / "rank.pt"
    payload = dict(config=config, qv=qv, kv=kv, state=model.state_dict(), seed=seed,
                   rank_weights=rank_weights, text_weights=text_weights,
                   train_sha256=TRAIN_SHA, pairs_sha256=PAIR_SHA)
    torch.save(payload, output)
    summary = dict(seed=seed, folds=FOLDS, config=config, params=params,
                   lexical_control_params=text_weights.numel(), train_sha256=TRAIN_SHA,
                   pairs_sha256=PAIR_SHA, checkpoint_sha256=digest(output),
                   preparation_cpu_sec=round(preparation,4), calibration_cpu_sec=round(calibration,4),
                   final_fit_cpu_sec=round(elapsed-preparation-calibration,4),
                   train_cpu_sec=round(elapsed,4), torch_version=str(torch.__version__),
                   rank={k:round(v,5) for k,v in zip((*FEATURES, "compatibility"),rank_weights.tolist())},
                   lexical={k:round(v,5) for k,v in zip(FEATURES,text_weights.tolist())})
    rendered = json.dumps(summary, indent=2) + "\n"
    (folder / "fit.json").write_text(rendered)
    print(rendered)


if __name__ == "__main__":
    main()

