"""Phase 8: score every test system once, with biored.eval (EVAL.md "Test scoring").

Reads configs/test_systems.yaml. Every listed prediction file must exist: scoring happens once,
after all systems have run. For each system: all EVAL.md metrics on the BC8-scored gold, and a
bootstrap CI for pair+type F1. Then the headline paired comparisons at 95% and 98.33%
(Bonferroni for three) and the fp32 three-seed mean +- sd.

Writes results/runs/test_<id>.json per system (MLflow too) and results/runs/test_scores.json,
which also records the SHA-256 of every prediction file it scored.
Usage: python scripts/score_test.py [--root DIR]
"""
import argparse
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
import yaml

from biored.eval import (
    bootstrap,
    count_matrix,
    entity_types,
    f1,
    load_preds,
    score,
    validate_preds,
)
from biored.testrun import load_test, preds_path
from biored.track import log_run

ap = argparse.ArgumentParser()
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
args = ap.parse_args()

man = yaml.safe_load(Path("configs/test_systems.yaml").read_text())
B = man["bootstrap"]
systems = {s["id"]: s for s in man["systems"]}
missing = [s["pred"] for s in systems.values() if not preds_path(s["pred"]).exists()]
if missing:
    sys.exit("not every system has test predictions yet; nothing scored. Missing:\n  " + "\n  ".join(missing))

splits, _, _ = load_test(args.data_config, args.root, splits=("test",))
docs = splits["test"]
gold, types = {d.pmid: list(d.relations) for d in docs}, entity_types(docs)
n_scored = int(count_matrix(gold, {}, "pair", types).sum(0)[2])


def boot(ca, cb=None):
    """biored.eval.bootstrap with extra percentile levels from the same resamples."""
    rng = np.random.default_rng(B["seed"])
    idx = rng.integers(0, len(ca), size=(B["n"], len(ca)))
    fa = f1(ca[idx].sum(axis=1))
    x = fa if cb is None else fa - f1(cb[idx].sum(axis=1))
    out = {}
    for lv in B["levels"]:
        a = (100 - lv) / 2
        out[f"ci{lv:g}"] = np.percentile(x, [a, 100 - a]).tolist()
    ref = bootstrap(ca, cb, n=B["n"], seed=B["seed"])              # same draws, 95% only
    assert np.allclose(out["ci95"], ref["diff_ci95" if cb is not None else "ci95"]), "bootstrap mismatch"
    if cb is None:
        out["f1"] = ref["f1"]
    else:
        out.update(diff=ref["diff"], p_two_sided=ref["p_two_sided"])
    return out


results, counts, hashes = {}, {}, {}
for sid, s in systems.items():
    path = preds_path(s["pred"])
    pred = load_preds(path)
    validate_preds(pred, docs)
    hashes[sid] = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    m = score(gold, pred, types)
    c = count_matrix(gold, pred, "pair_type", types)
    b = boot(c)
    m.update({f"f1_type_{k}": v for k, v in b.items() if k.startswith("ci")}
             | {"f1_type_ci95_lo": b["ci95"][0], "f1_type_ci95_hi": b["ci95"][1]})
    results[sid], counts[sid] = m, c
    flat = {k: v for k, v in m.items() if isinstance(v, (int, float))}
    log_run(f"test_{sid}", {"pred": s["pred"], "preds_sha256": hashes[sid], "label": s["label"]}, flat)

comparisons = []
for a, b in man["headline"]:
    r = boot(counts[a], counts[b])
    comparisons.append({"a": a, "b": b, **r})

fp32 = [sid for sid, s in systems.items() if s["kind"] == "encoder_fp32"]
seeds = {k: {"mean": st.mean(results[s][k] for s in fp32), "sd": st.stdev(results[s][k] for s in fp32)}
         for k in ("micro_f1_pair_type", "micro_f1_pair", "micro_f1_pair_type_novelty", "macro_f1_type")} \
    if len(fp32) > 1 else {}

Path("results/runs/test_scores.json").write_text(json.dumps(
    {"n_docs": len(docs), "n_scored_gold": n_scored, "preds_sha256": hashes, "systems": results,
     "headline": comparisons, "encoder_fp32_seeds": seeds, "bootstrap": B}, indent=2))

print(f"test: {len(docs)} abstracts, {n_scored} BC8-scored gold relations\n")
print(f"{'system':18s} {'F1 type':>8s} {'95% CI':>17s} {'pair':>7s} {'novelty':>8s} {'macro':>7s}")
for sid, m in results.items():
    print(f"{sid:18s} {m['micro_f1_pair_type']:8.4f}  [{m['f1_type_ci95'][0]:.4f}, {m['f1_type_ci95'][1]:.4f}]"
          f" {m['micro_f1_pair']:7.4f} {m['micro_f1_pair_type_novelty']:8.4f} {m['macro_f1_type']:7.4f}")
print("\nheadline comparisons (pair+type F1, a minus b, paired bootstrap):")
for c in comparisons:
    print(f"  {c['a']} - {c['b']}: {c['diff']:+.4f}  95% [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]  "
          f"98.33% [{c['ci98.33'][0]:+.4f}, {c['ci98.33'][1]:+.4f}]  p={c['p_two_sided']:.4f}")
if seeds:
    s = seeds["micro_f1_pair_type"]
    print(f"\nencoder fp32, {len(fp32)} seeds: pair+type F1 {s['mean']:.4f} +- {s['sd']:.4f}")
print("-> results/runs/test_scores.json")
