"""A small contrastive prompt/code model and paired, train-only score calibration."""
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F


def vocabulary(features, limit):
    counts = Counter(token for doc in features for token in doc)
    # Sorting breaks all count ties deterministically (no hash-seed dependence).
    terms = sorted((t for t in counts if counts[t] >= 2), key=lambda t:(-counts[t], t))
    return {token:i+1 for i, token in enumerate(terms[:limit-1])}


def pack(features, vocab):
    """Sorted sparse bags with explicit offsets for empty/OOV inputs."""
    ids, values, offsets = [], [], [0]
    for doc in features:
        for term in sorted(doc):
            if term in vocab:
                ids.append(vocab[term])
                values.append(doc[term])
        offsets.append(len(ids))
    return (torch.tensor(ids, dtype=torch.long), torch.tensor(offsets, dtype=torch.long),
            torch.tensor(values, dtype=torch.float32))


class Encoder(nn.Module):
    def __init__(self, q_size, k_size, width):
        super().__init__()
        self.prompt = nn.EmbeddingBag(q_size, width, mode="sum", include_last_offset=True)
        self.code = nn.EmbeddingBag(k_size, width, mode="sum", include_last_offset=True)
        for table in (self.prompt, self.code):
            nn.init.normal_(table.weight, std=0.1)

    def vectors(self, table, packed):
        ids, offsets, weights = packed
        weights = F.dropout(weights, p=0.15, training=self.training)
        return F.normalize(table(ids, offsets, per_sample_weights=weights), dim=-1)

    def forward(self, query, code, candidates):
        q = self.vectors(self.prompt, query)
        k = self.vectors(self.code, code)
        return (q[:, None] * k[candidates]).sum(-1)


def comparisons(labels):
    """Weight each training query equally regardless of its positive/negative counts."""
    both = (labels[:, :, None] == 1) & (labels[:, None, :] == 0)
    n = both.sum((1,2))
    if not n.any():
        raise ValueError("No verified positive/negative comparisons")
    row, good, bad = both.nonzero().T
    return row, good, bad, (1.0 / n[row]) / (n > 0).sum()


def fit_encoder(packed, candidates, labels, config, subset):
    model = Encoder(config["q_size"], config["k_size"], config["width"])
    opt = torch.optim.AdamW(model.parameters(), lr=0.02)
    active = labels.masked_fill(~subset[:, None], -1)
    row, pos, neg, scale = comparisons(active)
    for _ in range(config["steps"]):
        scores = model(*packed, candidates)
        loss = (F.softplus(1 + 8 * (scores[row, neg] - scores[row, pos])) * scale).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def calibrate(features, labels, subset):
    """Pairwise logistic ranker. Self-pairs have already been removed."""
    subset_labels = labels.masked_fill(~subset[:, None], -1)
    row, good, bad, scale = comparisons(subset_labels)
    spread = features[subset_labels >= 0].std(0).clamp_min(0.10)
    difference = (features[row, good] - features[row, bad]) / spread
    w = torch.zeros(features.size(-1), requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(set_to_none=True)
        loss = (F.softplus(-(difference @ w)) * scale).sum() + 0.02 * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach() / spread

