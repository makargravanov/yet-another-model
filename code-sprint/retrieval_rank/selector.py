"""Choose one unchanged indexed training function, given only a public prompt."""
from time import process_time

import torch

from .features import Code, Prompt, lexical
from .index import CACHE, K, TRAIN_SHA, Index, public, training
from .model import Encoder, pack


class Selector:
    @torch.inference_mode()
    def __init__(self, examples, payload):
        if any(set(doc) != {"id", "prompt", "code"} for doc in examples.values()):
            raise ValueError("Provide only train ID, prompt and candidate code")
        if payload["train_sha256"] != TRAIN_SHA:
            raise ValueError("Unexpected index")
        self.examples = examples
        self.index = Index(examples)
        self.positions = {uid:i for i,uid in enumerate(examples)}
        self.prompts = [Prompt(r["prompt"]) for r in examples.values()]
        self.bodies = [Code(r["code"]) for r in examples.values()]
        cfg = payload["config"]
        self.model = Encoder(cfg["q_size"], cfg["k_size"], cfg["width"]).eval()
        self.model.load_state_dict(payload["state"])
        code = pack([body.features for body in self.bodies], payload["kv"])
        self.codes = self.model.vectors(self.model.code, code)
        self.vocab = payload["qv"]
        self.primary = payload["rank_weights"]
        self.control = payload["text_weights"]

    @classmethod
    def load(cls, checkpoint=CACHE / "rank.pt"):
        payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
        return cls(public(training()), payload)

    @torch.inference_mode()
    def rerank(self, text, candidates):
        if not candidates:
            return []
        query = Prompt(text)
        inputs = pack([query.features()], self.vocab)
        representation = self.model.vectors(self.model.prompt, inputs)[0]
        ids = [self.positions[c["id"]] for c in candidates]
        dot = self.codes[ids] @ representation
        raw = torch.tensor([lexical(query, self.prompts[i], self.bodies[i], c)
                            for i,c in zip(ids, candidates)])
        calibrated = torch.cat((raw, dot[:, None]), dim=1) @ self.primary
        lexical_only = raw @ self.control
        return [dict(id=c["id"], tfidf=c["tfidf"], calibrated=a, lexical=b, compatibility=d)
                for c,a,b,d in zip(candidates, calibrated.tolist(), lexical_only.tolist(), dot.tolist())]

    def rank(self, text):
        t0 = process_time()
        candidates = self.index.top(text)
        t1 = process_time()
        scores = self.rerank(text, candidates)
        return scores, (t1 - t0, process_time() - t1)

    def choose(self, text):
        scores, _ = self.rank(text)
        best = pick(scores, "calibrated", K)
        return self.examples[scores[best]["id"]]["code"] if best is not None else ""


def pick(scores, scorer, k):
    """Stable argmax over the original TF-IDF prefix. Return a 0-based index."""
    return max(range(min(len(scores), k)), key=lambda i:scores[i][scorer], default=None)

