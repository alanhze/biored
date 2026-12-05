"""Phase 8: cold-start time of the Cloud Run service (deployed with --min-instances 0).

Before each request it waits --idle-minutes with no traffic, so Cloud Run has scaled the service to
zero (idle instances can be kept for up to 15 minutes). Check in the console that the instance
count shows 0 before the first request. It prints every 5 minutes while waiting, because a Codespace
counts terminal output as activity. Each result is appended to results/usage/cold_start.jsonl,
so an interrupted run continues; the summary (median and worst of --n) goes to
results/runs/cold_start_encoder_int8.json.

Usage: python bench/cold_start.py --url https://biored-extractor-....run.app [--n 5] [--idle-minutes 20]
"""
import argparse
import json
import statistics as st
import time
from pathlib import Path

import httpx

from biored.track import log_run

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--payload", default=None, help="default: the first file in data/payloads")
ap.add_argument("--n", type=int, default=5)
ap.add_argument("--idle-minutes", type=float, default=20)
args = ap.parse_args()

payload = Path(args.payload or min(Path("data/payloads").glob("*.json")))
out = Path("results/usage/cold_start.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)
rows = [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []
url = args.url.rstrip("/") + "/extract"

while len(rows) < args.n:
    print(f"[{time.strftime('%H:%M:%S')}] waiting {args.idle_minutes:g} min for scale-to-zero "
          f"({len(rows) + 1}/{args.n})", flush=True)
    end = time.time() + args.idle_minutes * 60
    while time.time() < end:                     # terminal output keeps the Codespace from idling out
        time.sleep(min(300, max(0.0, end - time.time())))
        if time.time() < end:
            print(f"  still waiting, {(end - time.time()) / 60:.0f} min left", flush=True)
    t0 = time.perf_counter()
    r = httpx.post(url, content=payload.read_bytes(), headers={"content-type": "application/json"}, timeout=300)
    row = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rtt_s": time.perf_counter() - t0,
           "server_s": float(r.headers.get("x-process-time", "nan")), "status": r.status_code}
    rows.append(row)
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(f"  cold request: {row['rtt_s']:.2f}s round trip, {row['server_s']:.3f}s in the app", flush=True)

t = [r["rtt_s"] for r in rows[: args.n]]
log_run("cold_start_encoder_int8", {"url": args.url, "idle_minutes": args.idle_minutes, "payload": payload.name,
                                    "first_utc": rows[0]["utc"], "last_utc": rows[args.n - 1]["utc"]},
        {"cold_median_s": st.median(t), "cold_worst_s": max(t), "n": len(t)})
print(f"cold start: median {st.median(t):.2f}s, worst {max(t):.2f}s over {len(t)}")
