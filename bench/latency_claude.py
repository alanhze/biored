"""Phase 8: Claude latency, 100 synchronous calls per arm, one at a time.

The same 100 test abstracts for every arm (the first 100 by PMID), sent from the Codespace with
the frozen arm settings and the 5-minute cache, as in the Phase 5 synchronous dev runs. One untimed
warm-up call writes the cache first. Time = request sent to full response received. No SDK
retries: a retry would hide a slow or failed call, so errors are counted instead.

Each call is appended to results/usage/latency_<arm>.jsonl (IDs, times and token counts only), so
an interrupted run continues where it stopped. The summary goes to results/runs/latency_<arm>.json
and includes the synchronous cost measured on these 100 calls.

Usage: python bench/latency_claude.py --arm haiku-on --place "GitHub Codespace, <region>" [--n 100]
"""
import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

import anthropic
import numpy as np

from biored.cost import load_prices, request_cost
from biored.frontier.freeze import frozen_arm
from biored.frontier.prompt import build_params
from biored.testrun import load_test
from biored.track import log_run

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True)
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--place", required=True, help="where the calls come from, e.g. 'GitHub Codespace, US East'")
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
args = ap.parse_args()

arm, system, phash = frozen_arm(args.arm)
sync_arm = {**arm, "cache_1h": False}
splits, _, eligible = load_test(args.data_config, args.root)
train, docs = splits["train"], splits["test"][: args.n]
out = Path(f"results/usage/latency_{args.arm}.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)
rows = [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []
done = {r["pmid"] for r in rows}
todo = [d for d in docs if d.pmid not in done]
client = anthropic.Anthropic(max_retries=0)

if todo:
    print(f"{args.arm} [{phash}]: {len(done)} calls on file, {len(todo)} to go; warm-up call ...", flush=True)
    try:
        client.messages.create(**build_params(sync_arm, docs[0], train, system, eligible))
    except anthropic.APIError as e:
        print(f"warm-up failed ({type(e).__name__}); continuing")
    with open(out, "a", encoding="utf-8") as f:
        for i, d in enumerate(todo, 1):
            p = build_params(sync_arm, d, train, system, eligible)
            row = {"pmid": d.pmid, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            t0 = time.perf_counter()
            try:
                msg = client.messages.create(**p)
                row.update(seconds=time.perf_counter() - t0, stop_reason=msg.stop_reason,
                           usage=msg.usage.model_dump(mode="json"))
            except anthropic.APIError as e:
                row.update(seconds=None, error=type(e).__name__)
            f.write(json.dumps(row) + "\n")
            f.flush()
            rows.append(row)
            if i % 10 == 0 or i == len(todo):
                print(f"  {len(rows)}/{len(docs)} calls, last {row['seconds'] or float('nan'):.1f}s", flush=True)

rows = [r for r in rows if r["pmid"] in {d.pmid for d in docs}]
times = [r["seconds"] for r in rows if r.get("seconds") is not None]
if not times:
    sys.exit("no successful calls")
prices = load_prices()[arm["model"]]
billed = [r["usage"] for r in rows if r.get("usage")]
p50, p95 = np.percentile(times, [50, 95])
metrics = {"p50_s": float(p50), "p95_s": float(p95), "mean_s": st.mean(times), "max_s": max(times),
           "n": len(times), "errors": sum(r.get("seconds") is None for r in rows),
           "refusals": sum(r.get("stop_reason") == "refusal" for r in rows),
           "mean_output_tokens": st.mean(u["output_tokens"] for u in billed),
           "sync_cost_per_1k_measured": 1000 * sum(request_cost(u, prices, batch=False) for u in billed) / len(rows)}
log_run(f"latency_{args.arm}", {"arm": args.arm, "prompt_hash": phash, "place": args.place,
                                "first_call_utc": min(r["utc"] for r in rows),
                                "last_call_utc": max(r["utc"] for r in rows),
                                "client_retries": 0, "cache": "5m", "docs": f"first {args.n} test PMIDs"}, metrics)
print(f"{args.arm}: p50 {p50:.2f}s p95 {p95:.2f}s over {len(times)} calls, {metrics['errors']} errors, "
      f"sync ${metrics['sync_cost_per_1k_measured']:.2f} per 1k")
