"""Phase 8: fp32 encoder test predictions for the three seeds, on CPU in the Codespace.

For each run it rebuilds the model from <weights>/<run>/model.pt (as resweep_margin.py does), first
reproduces the dev pair+type F1 recorded in results/runs/<run>.json at that run's none_margin, and
stops if it does not. Then it predicts test with the same margin and measures test truncation
(EVAL.md, Phase 6: "Test truncation is measured in Phase 8"). No test score is computed.

Writes results/preds/encoder_test_<tag>_nk<..>_s<seed>.jsonl and a run record per seed.
Usage:
  python scripts/predict_encoder_test.py --weights artifacts \
      encoder_dev_base_nk0.25_s13 encoder_dev_base_nk0.25_s21 encoder_dev_base_nk0.25_s42
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from biored.data import candidate_pairs
from biored.eval import entity_types, score
from biored.models.encoder import MARKERS, DocRE, collate, decode, encode, mark
from biored.testrun import load_test, write_test_preds

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--weights", default="artifacts")
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
ap.add_argument("--tol", type=float, default=0.002, help="allowed gap to the recorded dev F1 (fp16 GPU vs fp32 CPU)")
ap.add_argument("--threads", type=int, default=None)
ap.add_argument("--force", action="store_true")
args = ap.parse_args()
if args.threads:
    torch.set_num_threads(args.threads)

splits, allowed, eligible = load_test(args.data_config, args.root, splits=("train", "dev", "test"))
dev, test = splits["dev"], splits["test"]
gold_dev, types_dev = {d.pmid: list(d.relations) for d in dev}, entity_types(dev)

for name in args.runs:
    rec = json.loads(Path(f"results/runs/{name}.json").read_text())
    cfg, margin = rec["params"], rec["metrics"]["none_margin"]
    typed, max_len = cfg.get("typed", True), cfg.get("max_len", 512)
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    tok.add_special_tokens({"additional_special_tokens": MARKERS})        # same vocab as training
    w = Path(args.weights) / f"{name}.pt"
    w = w if w.exists() else Path(args.weights) / name / "model.pt"
    model = DocRE(cfg["model"], len(tok))
    model.load_state_dict(torch.load(w, map_location="cpu"))
    model.eval()

    def predict(docs, model=model, tok=tok, typed=typed, max_len=max_len, margin=margin):
        feats = [encode(d, tok, eligible, allowed, typed, max_len) for d in docs]
        pred = {}
        with torch.no_grad():
            for i in range(0, len(docs), 8):                               # same batching as training
                chunk = feats[i:i + 8]
                b = collate(chunk, tok.pad_token_id)
                tl, nl = model(**{k: b[k] for k in ("input_ids", "attention_mask", "ent_pos", "ent_mask", "pairs")})
                for j, (d, x) in enumerate(zip(docs[i:i + 8], chunk)):
                    k = len(x["pairs"])
                    pred[d.pmid] = decode(tl[j, :k].float(), nl[j, :k].float(), x["pair_ids"], margin)
        return pred, feats

    recorded = rec["metrics"]["micro_f1_pair_type"]
    got = score(gold_dev, predict(dev)[0], types_dev)["micro_f1_pair_type"]
    print(f"{name}: dev F1(type) recorded {recorded:.4f} at margin {margin}, reproduced {got:.4f}")
    if abs(got - recorded) > args.tol:
        raise SystemExit("  does not reproduce: wrong weights, tokenizer or code version; nothing written")

    t0 = time.time()
    pred, feats = predict(test)
    secs = time.time() - t0

    n_long = n_rel = n_lost = 0                                            # as in train_encoder.py
    for d, x in zip(test, feats):
        n_long += len(tok(mark(d, eligible, typed)[0])["input_ids"]) > max_len
        cands = set(candidate_pairs(d, allowed))
        reachable = [r.key for r in d.relations if r.key in cands]
        kept = set(x["pair_ids"])
        n_rel += len(reachable)
        n_lost += sum(k not in kept for k in reachable)
    ops = {"none_margin": margin, "dev_f1_type_reproduced": got, "cpu_s_per_abstract": secs / len(test),
           "trunc_doc_share": n_long / len(test), "trunc_rel_lost_share": n_lost / max(n_rel, 1)}
    print(f"  test truncation: {ops['trunc_doc_share']:.3f} of abstracts, {ops['trunc_rel_lost_share']:.3f} of "
          f"reachable gold relations; {ops['cpu_s_per_abstract']:.2f} CPU-s/abstract")
    write_test_preds(name.replace("encoder_dev_", "encoder_test_"), pred, test,
                     {"run": name, "model": cfg["model"], "seed": cfg.get("seed"), "precision": "fp32 CPU",
                      "weights": str(w)}, ops, force=args.force)
