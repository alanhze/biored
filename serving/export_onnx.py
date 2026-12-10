"""Phase 10: export the headline encoder to ONNX, quantize it to int8, write the serving bundle.

Runs on CPU in the Codespace. Reads the run's base model, max_len, typed and none_margin from
results/runs/<run>.json (the margin resweep_margin.py chose), builds the tokenizer the way training
did (base tokenizer + entity markers) and loads <weights>/<run>/model.pt.

Writes to --out (default artifacts/serve, git-ignored):
  model.onnx          fp32, for the parity checks only (not shipped)
  model.int8.onnx     dynamic int8 weights, what the API serves
  tokenizer/          tokenizer.json is what the API loads
  serving_config.json allowed type pairs, eligible types, typed, max_len, none_margin, run
Usage: python serving/export_onnx.py --run encoder_dev_base_nk0.25_s21
"""
import argparse
import json
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoTokenizer

from biored.models.encoder import MARKERS, DocRE, collate, encode
from biored.testrun import load_test

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="encoder_dev_base_nk0.25_s21")
ap.add_argument("--weights", default="artifacts")
ap.add_argument("--out", default="artifacts/serve")
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
args = ap.parse_args()

rec = json.loads(Path(f"results/runs/{args.run}.json").read_text())
cfg, margin = rec["params"], rec["metrics"]["none_margin"]
typed, max_len = cfg.get("typed", True), cfg.get("max_len", 512)
splits, allowed, eligible = load_test(args.data_config, args.root, splits=("train", "dev"))

tok = AutoTokenizer.from_pretrained(cfg["model"])
tok.add_special_tokens({"additional_special_tokens": MARKERS})
model = DocRE(cfg["model"], len(tok))
state = torch.load(Path(args.weights) / args.run / "model.pt", map_location="cpu")
model.load_state_dict(state)
model.eval()

# any dev abstract with 2+ candidate pairs and 2+ mentions on some entity, so every axis is exercised
sample = next(f for d in splits["dev"]
              if len((f := encode(d, tok, eligible, allowed, typed, max_len))["pairs"]) >= 2
              and max(len(p) for p in f["ent_pos"]) >= 2)
x = collate([sample], tok.pad_token_id)
names = ["input_ids", "attention_mask", "ent_pos", "ent_mask", "pairs"]
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
with torch.no_grad():
    torch.onnx.export(
        model, tuple(x[k] for k in names), str(out / "model.onnx"),
        input_names=names, output_names=["type_logits", "novelty_logits"],
        dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"},
                      "ent_pos": {0: "b", 1: "e", 2: "m"}, "ent_mask": {0: "b", 1: "e", 2: "m"},
                      "pairs": {0: "b", 1: "p"},
                      "type_logits": {0: "b", 1: "p"}, "novelty_logits": {0: "b", 1: "p"}},
        opset_version=17, dynamo=False)
# Dynamic quantization: weights stored as int8, activations quantized at run time, no calibration
# data. For seed 21 the file shrinks from 424.7 MB to 106.9 MB and dev pair+type F1 drops by 0.0014
# (results/runs/onnx_check_encoder_dev_base_nk0.25_s21.json); on test the served int8 model is 0.005
# below the same seed in fp32 (results/runs/test_scores.json).
quantize_dynamic(str(out / "model.onnx"), str(out / "model.int8.onnx"), weight_type=QuantType.QInt8)
tok.save_pretrained(out / "tokenizer")
(out / "serving_config.json").write_text(json.dumps({
    "run": args.run, "base_model": cfg["model"], "typed": typed, "max_len": max_len, "none_margin": margin,
    "allowed_pairs": sorted(sorted(p) for p in allowed),     # frozensets in Python; lists in JSON
    "eligible": sorted(eligible)}, indent=2))
for f in ("model.onnx", "model.int8.onnx"):
    print(f"{f}: {(out / f).stat().st_size / 2**20:.1f} MB")
print(f"none_margin {margin}, typed {typed}, max_len {max_len} -> {out}/")
