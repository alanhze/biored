"""Shared helpers for Phase 8 test runs.

Every test runner loads the splits the same way and writes its predictions through
write_test_preds(), which validates them, refuses to overwrite an earlier test run, and logs
operational numbers only (counts, failures, tokens, time). No runner prints a test score:
scripts/score_test.py scores every system once, at the end.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from biored.data import allowed_type_pairs, load_config, load_splits
from biored.eval import save_preds, validate_preds
from biored.track import log_run

PRED_DIR = Path("results/preds")


def by_pmid(docs):
    """Numeric PMID order: "the first 100 test abstracts" means the same 100 everywhere."""
    return sorted(docs, key=lambda d: (int(d.pmid) if d.pmid.isdigit() else float("inf"), d.pmid))


def load_test(data_config="configs/data.yaml", root=None, splits=("train", "test")):
    """Returns ({split: docs sorted by PMID}, allowed type pairs, eligible entity types).
    allowed/eligible come from train, exactly as in Phases 4-7."""
    paths = load_config(data_config, root)
    loaded = load_splits({s: paths[s] for s in splits})
    loaded = {s: by_pmid(d) for s, d in loaded.items()}
    allowed = allowed_type_pairs(loaded["train"]) if "train" in loaded else None
    eligible = {t for pair in allowed for t in pair} if allowed else None
    return loaded, allowed, eligible


def preds_path(name: str) -> Path:
    return PRED_DIR / f"{name}.jsonl"


def write_test_preds(name: str, pred: dict, docs, params: dict, ops: dict, force: bool = False) -> Path:
    """Validate, save once, log. `ops` must be numbers (they go to MLflow as metrics)."""
    path = preds_path(name)
    if path.exists() and not force:
        sys.exit(f"{path} already exists. Test predictions are written once; use --force only to redo a run "
                 "that crashed or was misconfigured (never because of its score), and say so in EVAL.md.")
    pred = {d.pmid: list(pred.get(d.pmid, [])) for d in docs}
    validate_preds(pred, docs)
    save_preds(pred, path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    ops = {**ops, "n_docs": len(docs), "n_pred": sum(len(r) for r in pred.values()),
           "docs_without_pred": sum(not r for r in pred.values())}
    log_run(name, {**params, "split": "test", "preds_sha256": sha}, ops)
    print(f"{name}: {ops['n_pred']} relations for {len(docs)} abstracts -> {path} (sha256 {sha}). "
          "Not scored; scripts/score_test.py scores everything at the end.")
    return path
