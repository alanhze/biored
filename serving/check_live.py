"""Phase 10: does a running API (local container or Cloud Run) give the answer check_onnx.py expects?

Sends the dev request saved by serving/check_onnx.py and compares the relations returned with the
int8 answer computed in-process (scores to 4 decimals).
Usage: python serving/check_live.py --url http://localhost:8080   (or the Cloud Run URL)
"""
import argparse
import json
import sys
from pathlib import Path

import httpx

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
args = ap.parse_args()
chk = Path("/tmp/biored_dev_check")
url = args.url.rstrip("/")


def key(rels):
    return sorted((r["entity1_id"], r["entity2_id"], r["type"], r["novel"], round(r["score"], 4)) for r in rels)


print("healthz:", httpx.get(f"{url}/healthz", timeout=300).json())
r = httpx.post(f"{url}/extract", content=(chk / "request.json").read_bytes(),
               headers={"content-type": "application/json"}, timeout=300)
r.raise_for_status()
same = key(r.json()["relations"]) == key(json.loads((chk / "expected.json").read_text())["relations"])
print(f"/extract: {len(r.json()['relations'])} relations, X-Process-Time {r.headers.get('x-process-time')} s, "
      f"identical to the in-process int8 answer: {same}")
sys.exit(0 if same else 1)
