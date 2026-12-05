"""Phase 8: the frozen co-occurrence baseline on test (variant from configs/baseline.yaml).

Writes results/preds/baseline_test.jsonl and results/runs/baseline_test.json (counts only).
Usage: python scripts/run_baseline_test.py [--root DIR] [--force]
"""
import argparse
from pathlib import Path

import yaml

from biored.models.baseline import CooccurrenceBaseline
from biored.testrun import load_test, write_test_preds

ap = argparse.ArgumentParser()
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

cfg = yaml.safe_load(Path("configs/baseline.yaml").read_text())
splits, _, _ = load_test(args.data_config, args.root)
model = CooccurrenceBaseline().fit(splits["train"])
same = bool(cfg["same_sentence_only"])
pred = {d.pmid: model.predict(d, same) for d in splits["test"]}
write_test_preds("baseline_test", pred, splits["test"],
                 {"model": "cooccurrence", "same_sentence_only": same}, {}, force=args.force)
