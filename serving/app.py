"""The extraction API (Phase 10): FastAPI, ONNX Runtime and tokenizers, with no torch.

POST /extract {"text", "entities": [{"id", "type", "mentions": [{"start", "end"}]}]}
  -> {"relations": [{"entity1_id", "entity2_id", "type", "novel", "score"}]}
GET /health -> {"ok": true, "run": <training run the bundle was exported from>}

Mention offsets are character offsets into text. score is the softmax probability of the
predicted type. extract() repeats biored.models.encoder.encode() and decode() in NumPy: same
markers, same truncation (max_len in serving_config.json), same candidate pairs, same none_margin.
serving/check_onnx.py checks this on dev: through this code path the fp32 ONNX model reproduces
the recorded dev F1 exactly, and int8 loses 0.0014
(results/runs/onnx_check_encoder_dev_base_nk0.25_s21.json).

BIORED_ART (default /app/artifacts) is the bundle written by serving/export_onnx.py, and
BIORED_MODEL (default model.int8.onnx) picks the model file in it. The ONNX session uses one
thread; the deployed service runs on 1 vCPU with concurrency 1 (README).
"""
import json
import os
import time
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request
from pydantic import BaseModel
from tokenizers import Tokenizer

from biored.features import LABELS, NOVELTY, mark

ART = os.environ.get("BIORED_ART", "/app/artifacts")
CFG = json.loads(Path(ART, "serving_config.json").read_text())
ALLOWED = {frozenset(p) for p in CFG["allowed_pairs"]}
ELIGIBLE = set(CFG["eligible"])
TOK = Tokenizer.from_file(f"{ART}/tokenizer/tokenizer.json")
TOK.enable_truncation(max_length=CFG["max_len"])
TOK.no_padding()


def load_session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


SESS = load_session(f"{ART}/{os.environ.get('BIORED_MODEL', 'model.int8.onnx')}")


class MentionIn(BaseModel):
    start: int
    end: int


class EntityIn(BaseModel):
    id: str
    type: str
    mentions: list[MentionIn]


class ExtractIn(BaseModel):
    text: str
    entities: list[EntityIn]


app = FastAPI()


# Server-side time per request. bench/latency_encoder.py records it, and bench/cost.py turns it
# into Cloud Run billable seconds.
@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time"] = f"{time.perf_counter() - t0:.4f}"
    return response


# The route was /healthz until commit 402f257: Cloud Run reserves paths ending in "z".
@app.get("/health")
def healthz():
    return {"ok": True, "run": CFG["run"]}


@app.post("/extract")
def extract(req: ExtractIn):
    # The request as a biored.data.Doc look-alike, so mark() is reused unchanged.
    ents = {}
    for e in req.entities:
        mentions = [SimpleNamespace(start=m.start, end=m.end, text=req.text[m.start:m.end])
                    for m in e.mentions]
        ents[e.id] = SimpleNamespace(id=e.id, type=e.type, mentions=mentions)
    doc = SimpleNamespace(pmid="request", text=req.text, entities=ents, relations=[])
    text, opens = mark(doc, ELIGIBLE, CFG["typed"])
    enc = TOK.encode(text)
    # Token index of each entity's opening markers. Markers cut off by truncation have no token.
    start_to_tok = {s: i for i, (s, e) in enumerate(enc.offsets) if e > s}
    ids = sorted(opens)
    pos = [[start_to_tok[c] for c in opens[i] if c in start_to_tok] for i in ids]
    index = {eid: k for k, eid in enumerate(ids)}
    # Candidate pairs as in biored.data.candidate_pairs(): the two entity types form an allowed
    # pair. As in encode(), both entities must still have a marker after truncation.
    pairs = [(a, b) for (a, ea), (b, eb) in combinations(sorted(ents.items()), 2)
             if frozenset({ea.type, eb.type}) in ALLOWED
             and a in index and b in index and pos[index[a]] and pos[index[b]]]
    if not pairs:
        return {"relations": []}
    # A batch of one document; marker lists are padded to the longest one (M).
    M = max(len(p) for p in pos)
    ent_pos = np.zeros((1, len(ids), M), dtype=np.int64)
    ent_mask = np.zeros((1, len(ids), M), dtype=bool)
    for k, p in enumerate(pos):
        ent_pos[0, k, :len(p)] = p
        ent_mask[0, k, :len(p)] = True
    type_logits, nov_logits = SESS.run(None, {
        "input_ids": np.array([enc.ids], dtype=np.int64),
        "attention_mask": np.ones((1, len(enc.ids)), dtype=np.int64),
        "ent_pos": ent_pos, "ent_mask": ent_mask,
        "pairs": np.array([[(index[a], index[b]) for a, b in pairs]], dtype=np.int64)})
    # As in decode(): softmax over LABELS, then keep the best non-None type
    # if it beats None by none_margin.
    exp = np.exp(type_logits[0] - type_logits[0].max(-1, keepdims=True))
    probs = exp / exp.sum(-1, keepdims=True)
    out = []
    for (a, b), p, n in zip(pairs, probs, nov_logits[0].argmax(-1)):
        best = int(p[1:].argmax()) + 1
        if p[best] > p[0] + CFG["none_margin"]:
            out.append({"entity1_id": a, "entity2_id": b, "type": LABELS[best],
                        "novel": NOVELTY[int(n)], "score": float(p[best])})
    return {"relations": out}
