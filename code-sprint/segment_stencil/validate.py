"""Frozen final greedy generation and paired analysis on exactly two development slices."""
import json
from time import process_time

import torch
from torch.nn.utils.rnn import pad_sequence

from architecture.common import encode_source, fingerprint
from architecture.generate import generate
from architecture.lex import BOS, PAD
from benchmark.evaluate import individual, read_jsonl, summarize
from broad_mix.retrieval_effect import shape
from broad_mix.retrieval_prepare import Index, NOTE
from .freeze import DEVELOPMENT, STRICT
from .lanes import PLAIN, SPLIT, MarkedVocabulary, build
from .run import ARMS, HOME, RUNS, check_freeze, engine_id

BATCH = 48
CAP = 192


def load(arm):
    path = RUNS / arm / "last.pt"
    state = torch.load(path, weights_only=True, map_location="cpu")
    config, meta = state["config"], state["meta"]
    if (arm not in ARMS or config["model"] != arm or meta["step"] != 1800
            or config["recovery_engine_sha256"] != engine_id()):
        raise ValueError("Unexpected arm, step or engine fingerprint")
    model = build(arm,len(state["tokens"]),config["width"])
    model.load_state_dict(state["state_dict"])
    vocabulary = MarkedVocabulary(state["tokens"],config["symbols"],config["arg_slots"])
    return model.eval(), vocabulary, config, meta


def verified_runs():
    paired, signature = {}, None
    for arm in ARMS:
        model, vocab, config, meta = load(arm)
        control = {k:v for k,v in config.items() if k not in ("model","out")}
        counts = {k:meta[k] for k in ("step","examples","target_tokens","source_tokens")}
        key = (vocab.tokens, control, counts)
        if signature is not None and signature != key:
            raise ValueError("Arms do not share paired settings, tokens or vocabulary")
        signature = key
        paired[arm] = (model, vocab, meta)
    return paired


def cache_bytes(tensors):
    # Underlying storage, not merely visible views. Deduplicate packed key/value memory.
    unique = {t.untyped_storage().data_ptr():t.untyped_storage().nbytes() for t in tensors}
    return sum(unique.values())


@torch.inference_mode()
def peak_cache(model, vocab, inputs):
    """Resident source + steady-state target cache only. Excludes transient activations."""
    largest = {}
    for start in range(0,len(inputs),BATCH):
        texts = [q["prompt"] for q in inputs[start:start+BATCH]]
        src = [encode_source(vocab,text,vocab.bindings(text)) for text in texts]
        x = pad_sequence(src,batch_first=True,padding_value=PAD)
        memory = model.encode(x)
        token = x.new_full((len(texts),1),BOS)
        state = None
        # After 9 steps each width-8 history holds its full 9-slice backing storage.
        for _ in range(10):
            _, state = model.decode(memory,token,state)
        info = dict(batch=len(texts), padded_source=x.size(1), source_bytes=cache_bytes(memory),
                    history_bytes=cache_bytes(state), total_bytes=cache_bytes((*memory,*state)))
        if info["total_bytes"] > largest.get("total_bytes",0):
            largest = info
    return largest


def predict_all(models):
    """Freeze every choice from public text before evaluating any predictions."""
    results = {}
    for name,paths in DEVELOPMENT.items():
        for label,task_path in zip(("clean","hinted"),paths):
            inputs = [dict(id=uid,prompt=r["prompt"]) for uid,r in read_jsonl(task_path).items()]
            for arm,(model,vocab,_) in models.items():
                begin = process_time()
                predictions, stats = generate(model,vocab,inputs,BATCH,CAP)
                stats["cpu_seconds"] = round(process_time()-begin,4)
                stats["peak_cache"] = peak_cache(model,vocab,inputs)
                if label == "clean" and arm == SPLIT:
                    original = build(PLAIN,len(vocab.tokens),128).eval()
                    original.load_state_dict(model.state_dict())
                    if predictions != generate(original,vocab,inputs,BATCH,CAP)[0]:
                        raise ValueError("Clean prediction replay differs")
                    stats["identical_clean_replay"] = len(inputs)
                path = RUNS / arm / f"{name}-{label}.jsonl"
                path.write_text("".join(json.dumps(r)+"\n" for r in predictions))
                stats["predictions_sha256"] = fingerprint(path)
                results.setdefault(name,{})[arm + "_" + label] = stats
                print(name,arm,label,stats["generated_tokens"],stats["cpu_seconds"],flush=True)
    return results


def compare(records, first, second):
    a = {r["id"] for r in records if r[first]["passed"]}
    b = {r["id"] for r in records if r[second]["passed"]}
    return dict(n=len(records), before=len(a), after=len(b), gained=len(b-a), lost=len(a-b),
                both=len(a & b), neither=len(records)-len(a | b))


def comparisons(records):
    pairs = dict(hinted=(PLAIN+"_hinted",SPLIT+"_hinted"),
                 clean=(PLAIN+"_clean",SPLIT+"_clean"),
                 marked_add_hint=(PLAIN+"_clean",PLAIN+"_hinted"),
                 segmented_add_hint=(SPLIT+"_clean",SPLIT+"_hinted"))
    return {key:compare(records,*sides) for key,sides in pairs.items()}


def public_retrieval_check(train, clean, hinted):
    """Ensure the precomputed hint also wins without group metadata or references."""
    corpus = [dict(id=uid, prompt=r["prompt"], code=r["code"]) for uid,r in train.items()]
    index = Index(corpus)
    for uid,q in clean.items():
        candidate = index.nearest(dict(id=uid,prompt=q["prompt"]))
        if (candidate is None or candidate["id"] != hinted[uid]["retrieved_id"]
                or q["prompt"] + NOTE + candidate["code"] != hinted[uid]["prompt"]):
            raise ValueError(f"{uid}: hint could not be replicated using only public text")
    return len(clean)


def analyze(name, stats):
    clean, hinted = map(read_jsonl,DEVELOPMENT[name])
    train = read_jsonl(STRICT)
    pool = {uid:dict(id=uid,code=train[r["retrieved_id"]]["code"]) for uid,r in hinted.items()}
    predictions = {"copy":pool}
    for arm in ARMS:
        for label in ("hinted","clean"):
            key = arm+"_"+label
            path = RUNS / arm / f"{name}-{label}.jsonl"
            if fingerprint(path) != stats[key]["predictions_sha256"]:
                raise ValueError("Predictions changed since generation")
            predictions[key] = read_jsonl(path)
    if any(p.keys() != clean.keys() for p in predictions.values()):
        raise ValueError("Unpaired predictions")
    outcomes = {key:{r["id"]:r for r in individual(clean,preds)}
                for key,preds in predictions.items()}
    scores = {key:summarize(list(values.values())) for key,values in outcomes.items()}
    items = []
    for uid,q in clean.items():
        record = {"id":uid}
        src = shape(pool[uid]["code"])
        for key,preds in predictions.items():
            answer = preds[uid]["code"]
            record[key] = dict(passed=outcomes[key][uid]["passed"],status=outcomes[key][uid]["status"],
                               same_ast=src is not None and src == shape(answer),
                               verbatim=pool[uid]["code"] == answer)
        items.append(record)
    details = RUNS / f"{name}-cases.jsonl"
    details.write_text("".join(json.dumps(r)+"\n" for r in items))
    for key,v in stats.items():
        v.update(scores[key])
        v["same_ast_as_hint"] = sum(r[key]["same_ast"] for r in items)
        v["verbatim_hint"] = sum(r[key]["verbatim"] for r in items)
        v["passes_same_ast"] = sum(r[key]["same_ast"] and r[key]["passed"] for r in items)
    bad = [r for r in items if not r["copy"]["passed"]]
    definite = [r for r in bad if r["copy"]["status"] in ("wrong","runtime")]
    good = [r for r in items if r["copy"]["passed"]]
    return dict(copy=scores["copy"], predictions=stats, all=comparisons(items),
                public_retrieval_replayed=public_retrieval_check(train,clean,hinted),
                hint_passes=comparisons(good), hint_fails_guard=comparisons(bad),
                hint_wrong_answer_or_runtime=comparisons(definite), details_sha256=fingerprint(details))


def main():
    torch.set_num_threads(1)
    check_freeze()
    models = verified_runs()
    training = {arm:dict(meta, checkpoint_sha256=fingerprint(RUNS / arm / "last.pt"))
                for arm,(_,_,meta) in models.items()}
    results = predict_all(models)
    report = dict(threads=1,batch=BATCH,max_new_tokens=CAP,params=603366,seed=17,
                  freeze_sha256=fingerprint(HOME/"freeze.json"), training=training,
                  development={name:analyze(name,stats) for name,stats in results.items()})
    path = RUNS / "validation.json"
    path.write_text(json.dumps(report,indent=2)+"\n")
    for name,values in report["development"].items():
        print(name,values["all"],values["hint_wrong_answer_or_runtime"]["hinted"])


if __name__ == "__main__":
    main()

