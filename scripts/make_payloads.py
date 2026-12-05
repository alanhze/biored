"""One /extract request body per test abstract, for the Phase 8 encoder latency run.

Writes data/payloads/<pmid>.json in the serving API's schema (text, entities with mention
offsets). data/ is git-ignored: the payloads hold abstract text.
Usage: python scripts/make_payloads.py [--root DIR] [--out data/payloads]
"""
import argparse
import json
from pathlib import Path

from biored.testrun import load_test

ap = argparse.ArgumentParser()
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
ap.add_argument("--out", default="data/payloads")
args = ap.parse_args()

splits, _, _ = load_test(args.data_config, args.root, splits=("test",))
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
for d in splits["test"]:
    body = {"text": d.text,
            "entities": [{"id": e.id, "type": e.type,
                          "mentions": [{"start": m.start, "end": m.end} for m in e.mentions]}
                         for e in sorted(d.entities.values(), key=lambda e: e.id)]}
    (out / f"{d.pmid}.json").write_text(json.dumps(body), encoding="utf-8")
print(f"wrote {len(splits['test'])} payloads to {out}/")
