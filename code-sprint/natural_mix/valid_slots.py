"""Ablate invalid per-prompt token IDs, not Python syntax or answer likelihood."""
import argparse
from pathlib import Path
import json

import torch

from architecture.generate import generate, load
from benchmark.evaluate import individual, metrics, read_jsonl


class ValidSlots:
    def __init__(self, model, vocab, inputs):
        self.model = model
        self.vocab = vocab
        self.masks = self.make_mask(vocab,inputs)

    @staticmethod
    def make_mask(vocab,inputs):
        vocab_size=len(vocab.tokens)
        first=vocab_size-vocab.symbols-vocab.arg_slots
        mask=torch.zeros(len(inputs),1,vocab_size,dtype=torch.bool)
        mask[:,:,first:]=True
        for row, item in enumerate(inputs):
            for token in vocab.bindings(item["prompt"]).values():
                mask[row,0,token]=False
        return mask

    def encode(self, prompts):
        return self.model.encode(prompts)

    def decode(self, memory, token, state):
        logits, state = self.model.decode(memory,token,state)
        return logits.masked_fill(self.masks.to(logits.device),-torch.inf), state


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks",type=Path,required=True)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    tasks=read_jsonl(args.tasks)
    if {r["split"] for r in tasks.values()} != {"val"}:
        raise ValueError("This exploratory comparator is validation-only.")
    model,vocab,meta=load(args.run/"last.pt")
    if meta["step"]!=json.loads((args.run/"config.json").read_text())["steps"]:
        raise ValueError("Need the completed last checkpoint.")
    inputs=[dict(id=r["id"],prompt=r["prompt"]) for r in tasks.values()]
    all_predictions={}
    unbound=0
    for start in range(0,len(inputs),48):
        part=inputs[start:start+48]
        wrapped=ValidSlots(model,vocab,part)
        unbound+=int(wrapped.masks.sum())
        pred,_=generate(wrapped,vocab,part)
        all_predictions.update((r["id"],r) for r in pred)
    result=metrics(list(individual(tasks,all_predictions)))
    result.update(total_invalid_slot_ids_masked=unbound,
                  decoding="Mask unused local tokens before greedy autoregression; no grammar or reranker.")
    output=json.dumps(result,indent=2)+"\n"
    args.out.write_text(output)
    print(result["passed"],result["n"],result["statuses"])


if __name__=="__main__":
    main()
