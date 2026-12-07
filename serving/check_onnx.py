"""Phase 10 checks, on dev only. Run after serving/export_onnx.py.

1. Parity: on 20 dev abstracts, fp32 ONNX logits match PyTorch within 1e-3 (same encode() inputs).
2. The API's own code path: serving/app.py's extract() with the fp32 model must reproduce the dev
   pair+type F1 recorded for the run (within 0.002). This checks tokenization, marks, candidate
   pairs and none_margin, not only the network. Then the int8 model through the same path; its
   dev drop goes in EVAL.md and the model card.
3. File sizes.
It also saves one dev request and the int8 answer to /tmp/biored_dev_check/, so
serving/check_live.py can confirm the container and Cloud Run answer identically.
Logs results/runs/onnx_check_<run>.json. Exit code 1 if check 1 or 2 fails.
Usage: python serving/check_onnx.py [--art artifacts/serve]
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from biored.data import Relation
from biored.eval import entity_types, score
from biored.models.encoder import MARKERS, DocRE, collate, decode, encode
from biored.testrun import load_test
from biored.track import log_run

ap = argparse.ArgumentParser()
ap.add_argument("--art", default="artifacts/serve")
ap.add_argument("--weights", default="artifacts")
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
args = ap.parse_args()

os.environ["BIORED_ART"] = args.art
spec = importlib.util.spec_from_file_location("serving_app", "serving/app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)
run = app.CFG["run"]
rec = json.loads(Path(f"results/runs/{run}.json").read_text())
cfg = rec["params"]
typed, max_len, margin = app.CFG["typed"], app.CFG["max_len"], app.CFG["none_margin"]

splits, allowed, eligible = load_test(args.data_config, args.root, splits=("train", "dev"))
dev = splits["dev"]
gold, types = {d.pmid: list(d.relations) for d in dev}, entity_types(dev)
tok = AutoTokenizer.from_pretrained(cfg["model"])
tok.add_special_tokens({"additional_special_tokens": MARKERS})
model = DocRE(cfg["model"], len(tok))
model.load_state_dict(torch.load(Path(args.weights) / run / "model.pt", map_location="cpu"))
model.eval()
fp32 = app.load_session(f"{args.art}/model.onnx")
names = ["input_ids", "attention_mask", "ent_pos", "ent_mask", "pairs"]

# 1. logits parity on the real candidate pairs (abstracts with none are skipped: collate pads them
#    with a dummy pair the API never computes), and PyTorch predictions one abstract at a time
diff, n_par, torch_pred = 0.0, 0, {}
for d in dev:
    f = encode(d, tok, eligible, allowed, typed, max_len)
    x = collate([f], tok.pad_token_id)
    with torch.no_grad():
        tl, nl = model(**{k: x[k] for k in names})
    k = len(f["pairs"])
    torch_pred[d.pmid] = decode(tl[0, :k], nl[0, :k], f["pair_ids"], margin)
    if k and n_par < 20:
        ot, on = fp32.run(None, {n: x[n].numpy() for n in names})
        diff = max(diff, float(np.abs(ot[0, :k] - tl.numpy()[0, :k]).max()),
                   float(np.abs(on[0, :k] - nl.numpy()[0, :k]).max()))
        n_par += 1
print(f"1. parity on {n_par} dev abstracts: max |ONNX fp32 - PyTorch| = {diff:.2e} (limit 1e-3)")


# 2. the API code path, fp32 then int8
def request(d):
    return app.ExtractIn(text=d.text, entities=[
        {"id": e.id, "type": e.type, "mentions": [{"start": m.start, "end": m.end} for m in e.mentions]}
        for e in d.entities.values()])


def api_preds():
    return {d.pmid: [Relation(r["entity1_id"], r["entity2_id"], r["type"], r["novel"])
                     for r in app.extract(request(d))["relations"]] for d in dev}


recorded = rec["metrics"]["micro_f1_pair_type"]
app.SESS = fp32
api32 = api_preds()
f32 = score(gold, api32, types)["micro_f1_pair_type"]
differ = sum(set(api32[p]) != set(torch_pred[p]) for p in api32)
app.SESS = app.load_session(f"{args.art}/model.int8.onnx")
api8 = api_preds()
f8 = score(gold, api8, types)["micro_f1_pair_type"]
print(f"2. dev pair+type F1: recorded {recorded:.4f}, API path fp32 {f32:.4f} "
      f"({differ} of {len(dev)} abstracts differ from PyTorch), API path int8 {f8:.4f} (drop {recorded - f8:+.4f})")

mb = {n: Path(args.art, n).stat().st_size / 2**20 for n in ("model.onnx", "model.int8.onnx")}
print(f"3. sizes: fp32 {mb['model.onnx']:.1f} MB, int8 {mb['model.int8.onnx']:.1f} MB")

d = next((d for d in dev if api8[d.pmid]), dev[0])
chk = Path("/tmp/biored_dev_check")
chk.mkdir(exist_ok=True)
(chk / "request.json").write_text(request(d).model_dump_json())
(chk / "expected.json").write_text(json.dumps(app.extract(request(d))))

ok = diff < 1e-3 and abs(f32 - recorded) <= 0.002
log_run(f"onnx_check_{run}", {"run": run, "art": args.art, "split": "dev"},
        {"max_abs_logit_diff": diff, "dev_f1_recorded": recorded, "dev_f1_onnx_fp32": f32,
         "dev_f1_onnx_int8": f8, "int8_drop": recorded - f8, "docs_differ_fp32": differ,
         "mb_fp32": mb["model.onnx"], "mb_int8": mb["model.int8.onnx"]})
print("ALL CHECKS PASS" if ok else "FAILED: do not deploy")
sys.exit(0 if ok else 1)
