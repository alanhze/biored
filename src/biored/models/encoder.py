"""BiomedBERT document-level relation extractor (the model behind the API).

One forward pass per abstract scores every candidate entity pair:

1. mark() wraps each mention of an eligible entity in typed marker tokens, e.g. "[GENE] BRCA1 [/GENE]".
2. The marked abstract is encoded once, truncated to max_len tokens (512). A pair is dropped if
   truncation removed every marker of one of its entities.
3. An entity's vector is the logsumexp over the hidden states at its opening markers.
4. A pair is scored from a+b, a*b and |a-b| of its two entity vectors, plus the [CLS] vector. These
   features are symmetric, so (a, b) and (b, a) get the same score; the BC8 scorer also treats a
   relation as an unordered ID pair.
5. Two heads: relation type (LABELS: None + 8 types) and novelty (NOVELTY). decode() predicts a
   relation when the best type beats None by none_margin, chosen on dev.

Encoding the abstract once and scoring all pairs from that encoding keeps CPU serving to one forward
pass per request, however many entity pairs the abstract has. The price is the 512-token limit:
15.5% of train+dev and 24% of test abstracts are truncated, losing 1.4% and 1.8% of reachable gold
relations (results/runs/encoder_dev_base_nk0.25_s21.json, encoder_test_base_nk0.25_s21.json).

The label lists, the markers and mark() live in biored.features, which imports no torch so the
serving image can use them. They are re-exported here because training and export scripts import
them from this module.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from biored.data import Relation, candidate_pairs
from biored.features import (  # noqa: F401 (re-exported)
    LABELS,
    MARKERS,
    NOVELTY,
    SHORT,
    TAGS,
    mark,
)


def encode(doc, tok, eligible, allowed, typed=True, max_len=512, neg_keep=None, rng=None):
    """Model inputs and labels for one document.

    `eligible` is the set of entity types that get markers and `allowed` the entity-type pairs
    that form candidates (both derived from train). Returns a dict with input_ids; ent_pos, the
    token positions of each entity's opening markers; pairs, as index pairs into ent_pos; labels
    (index into LABELS, 0 = None); novel (index into NOVELTY, -100 for None pairs, which the loss
    ignores); and pair_ids, the entity ID pairs that decode() needs. For training, neg_keep and rng
    keep each None pair with probability neg_keep; new negatives are drawn every epoch.
    """
    text, opens = mark(doc, eligible, typed)
    enc = tok(text, truncation=True, max_length=max_len, return_offsets_mapping=True)
    start_to_tok = {s: i for i, (s, e) in enumerate(enc["offset_mapping"]) if e > s}
    ents = sorted(opens)
    index = {eid: i for i, eid in enumerate(ents)}
    ent_pos = [[start_to_tok[c] for c in opens[eid] if c in start_to_tok] for eid in ents]
    gold = {r.key: r for r in doc.relations}
    pairs, labels, novel = [], [], []
    for a, b in candidate_pairs(doc, allowed):
        if a not in index or b not in index or not ent_pos[index[a]] or not ent_pos[index[b]]:
            continue                       # an entity was cut off by truncation
        r = gold.get((a, b))
        if r is None and neg_keep is not None and rng.random() > neg_keep:
            continue                       # downsample negatives (training only)
        pairs.append((index[a], index[b]))
        labels.append(LABELS.index(r.type) if r else 0)
        novel.append(NOVELTY.index(r.novel) if r else -100)   # -100 = ignored by the loss
    return {"input_ids": enc["input_ids"], "ent_pos": ent_pos, "pairs": pairs, "labels": labels,
            "novel": novel, "pair_ids": [(ents[i], ents[j]) for i, j in pairs]}


def collate(batch, pad_id):
    """Pad encode() outputs into tensors. B documents, padded to the longest text (T tokens), the
    most entities (E), the most markers per entity (M) and the most pairs (P). Padded pairs get
    label -100, so the loss skips them; ent_mask marks the real marker positions."""
    B, T = len(batch), max(len(x["input_ids"]) for x in batch)
    E = max(1, max(len(x["ent_pos"]) for x in batch))
    M = max([1] + [len(p) for x in batch for p in x["ent_pos"]])
    P = max(1, max(len(x["pairs"]) for x in batch))
    out = {"input_ids": torch.full((B, T), pad_id), "attention_mask": torch.zeros(B, T, dtype=torch.long),
           "ent_pos": torch.zeros(B, E, M, dtype=torch.long), "ent_mask": torch.zeros(B, E, M, dtype=torch.bool),
           "pairs": torch.zeros(B, P, 2, dtype=torch.long),
           "labels": torch.full((B, P), -100), "novel": torch.full((B, P), -100)}
    for i, x in enumerate(batch):
        n = len(x["input_ids"])
        out["input_ids"][i, :n] = torch.tensor(x["input_ids"])
        out["attention_mask"][i, :n] = 1
        for j, p in enumerate(x["ent_pos"]):
            out["ent_pos"][i, j, :len(p)] = torch.tensor(p, dtype=torch.long)
            out["ent_mask"][i, j, :len(p)] = True
        k = len(x["pairs"])
        if k:
            out["pairs"][i, :k] = torch.tensor(x["pairs"])
            out["labels"][i, :k] = torch.tensor(x["labels"])
            out["novel"][i, :k] = torch.tensor(x["novel"])
    return out


class DocRE(nn.Module):
    """BiomedBERT encoder plus a pair classifier with a type head and a novelty head.

    `vocab_size` is the tokenizer size after the marker tokens were added. forward() returns
    type_logits [B, P, len(LABELS)] and novelty_logits [B, P, 2], one row per candidate pair.
    """

    def __init__(self, name: str, vocab_size: int, dropout: float = 0.1):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        self.enc.resize_token_embeddings(vocab_size)
        h = self.enc.config.hidden_size
        self.mlp = nn.Sequential(nn.Linear(4 * h, h), nn.GELU(), nn.Dropout(dropout))
        self.type_head = nn.Linear(h, len(LABELS))
        self.nov_head = nn.Linear(h, len(NOVELTY))

    def forward(self, input_ids, attention_mask, ent_pos, ent_mask, pairs):
        H = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state   # [B,T,h]
        B, E, M = ent_pos.shape
        h = H.size(-1)
        g = torch.gather(H, 1, ent_pos.reshape(B, E * M, 1).expand(-1, -1, h)).reshape(B, E, M, h)
        # padding slots get -1e4, so they add (numerically) nothing to the logsumexp below
        g = g.float().masked_fill(~ent_mask.unsqueeze(-1), -1e4)
        ent = torch.logsumexp(g, dim=2)                                                       # [B,E,h]
        ea = torch.gather(ent, 1, pairs[..., :1].expand(-1, -1, h))
        eb = torch.gather(ent, 1, pairs[..., 1:].expand(-1, -1, h))
        cls = H[:, :1].float().expand(-1, pairs.size(1), -1)
        x = self.mlp(torch.cat([ea + eb, ea * eb, (ea - eb).abs(), cls], dim=-1))
        return self.type_head(x), self.nov_head(x)


def loss_fn(type_logits, nov_logits, labels, novel, nov_weight=0.5):
    """Type cross-entropy over all real pairs, plus nov_weight times novelty cross-entropy over
    related pairs only. The novelty term is skipped when no pair in the batch is related, because
    cross-entropy over targets that are all ignored (-100) is NaN."""
    loss = F.cross_entropy(type_logits.reshape(-1, len(LABELS)).float(), labels.reshape(-1))
    if (novel != -100).any():
        loss = loss + nov_weight * F.cross_entropy(nov_logits.reshape(-1, 2).float(), novel.reshape(-1))
    return loss


def decode(type_logits, nov_logits, pair_ids, none_margin=0.0) -> list[Relation]:
    """One document. Predict a relation when the best type beats None by none_margin (tuned on dev).

    Probabilities are a softmax over LABELS; the novelty label is the argmax of the novelty head.
    serving/app.py applies the same rule in NumPy.
    """
    probs, nov = type_logits.softmax(-1), nov_logits.argmax(-1)
    out = []
    for (a, b), p, n in zip(pair_ids, probs, nov):
        best = int(p[1:].argmax()) + 1
        if p[best] > p[0] + none_margin:
            out.append(Relation(a, b, LABELS[best], NOVELTY[int(n)]))
    return out
