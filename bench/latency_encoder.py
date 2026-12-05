"""Phase 8: latency of the served int8 encoder; its answers are its test predictions.

20 untimed warm-up requests, then all 400 test abstracts one at a time, in PMID order, from the
Codespace. Records client round-trip time and the server's X-Process-Time header. A request that
fails in the timed pass is counted as an error and sent once more, untimed, so the abstract still
gets the service's answer.

Writes results/preds/encoder_int8_served_test.jsonl (through write_test_preds: once only),
results/usage/latency_encoder_int8.jsonl (times per request) and results/runs/latency_encoder_int8.json.
Usage: python bench/latency_encoder.py --url https://biored-extractor-....run.app --place "GitHub Codespace, <region>"
"""
import argparse
import json
import statistics as st
import time
from pathlib import Path

import httpx
import numpy as np

from biored.cost import billable_seconds
from biored.data import Relation
from biored.testrun import load_test, write_test_preds
from biored.track import log_run

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--place", required=True)
ap.add_argument("--payloads", default="data/payloads")
ap.add_argument("--warmup", type=int, default=20)
ap.add_argument("--timeout", type=float, default=60)
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

splits, _, _ = load_test(args.data_config, args.root, splits=("test",))
docs = splits["test"]
bodies = {d.pmid: (Path(args.payloads) / f"{d.pmid}.json").read_bytes() for d in docs}
url = args.url.rstrip("/") + "/extract"
headers = {"content-type": "application/json"}
client = httpx.Client(timeout=args.timeout)


def call(pmid):
    t0 = time.perf_counter()
    r = client.post(url, content=bodies[pmid], headers=headers)
    rtt = time.perf_counter() - t0
    r.raise_for_status()
    return rtt, float(r.headers.get("x-process-time", "nan")), r.json()["relations"]


def to_rels(items):
    return [Relation(x["entity1_id"], x["entity2_id"], x["type"], x["novel"]) for x in items]


print(f"warm-up: {args.warmup} requests", flush=True)
for d in docs[: args.warmup]:
    try:
        call(d.pmid)
    except httpx.HTTPError as e:
        print(f"  warm-up error {type(e).__name__}")

rows, pred = [], {}
start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
for i, d in enumerate(docs, 1):
    try:
        rtt, server, rels = call(d.pmid)
        rows.append({"pmid": d.pmid, "rtt_s": rtt, "server_s": server, "n_rel": len(rels)})
        pred[d.pmid] = to_rels(rels)
    except httpx.HTTPError as e:
        rows.append({"pmid": d.pmid, "rtt_s": None, "server_s": None, "error": type(e).__name__})
    if i % 50 == 0:
        print(f"  {i}/{len(docs)}", flush=True)
end = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

for r in rows:
    if r.get("error"):
        _, _, rels = call(r["pmid"])                 # untimed second try, for the prediction only
        pred[r["pmid"]] = to_rels(rels)

usage = Path("results/usage/latency_encoder_int8.jsonl")
usage.parent.mkdir(parents=True, exist_ok=True)
usage.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
rtt = [r["rtt_s"] for r in rows if r["rtt_s"] is not None]
srv = [r["server_s"] for r in rows if r["server_s"] is not None]
p50, p95 = np.percentile(rtt, [50, 95])
s50, s95 = np.percentile(srv, [50, 95])
metrics = {"p50_s": float(p50), "p95_s": float(p95), "mean_s": st.mean(rtt), "max_s": max(rtt),
           "server_p50_s": float(s50), "server_p95_s": float(s95), "server_mean_s": st.mean(srv),
           "billable_s_per_request": billable_seconds(srv), "n": len(rtt),
           "errors": sum(r["rtt_s"] is None for r in rows)}
params = {"url": args.url, "place": args.place, "first_call_utc": start, "last_call_utc": end,
          "warmup": args.warmup, "order": "test PMIDs ascending"}
log_run("latency_encoder_int8", params, metrics)
write_test_preds("encoder_int8_served_test", pred, docs, {"model": "BiomedBERT int8 ONNX, served", **params},
                 {}, force=args.force)
print(f"client p50 {p50 * 1000:.0f} ms, p95 {p95 * 1000:.0f} ms; server p50 {s50 * 1000:.0f} ms; "
      f"{metrics['errors']} errors")
