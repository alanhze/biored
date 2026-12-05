"""Phase 8: cost per 1,000 abstracts for every system, from recorded usage.

Claude, from the per-abstract usage rows of each test batch run (results/usage/frontier_test_<arm>.jsonl):
  batch_cache   Batch API + prompt caching, as run: the headline figure (each arm's cheapest setup)
  sync_cache    the same token counts at standard (non-batch) prices
  sync_nocache  the same calls with nothing cached, standard prices
  sync_measured the 100 synchronous latency calls (5-minute cache), scaled to 1,000
All billed requests count, refusals and max_tokens stops included; errored items are not billed.
Encoder: Cloud Run request-based billing at 1 vCPU / 2 GiB, from the server time of the latency run,
each request rounded up to 0.1 s. QLoRA: T4 GPU-seconds, not dollars (it is not served).

Writes results/runs/cost_test.json. Usage: python bench/cost.py
"""
import json
import statistics as st
from pathlib import Path

import yaml

from biored.cost import encoder_per_1k, load_prices, request_cost

manifest = yaml.safe_load(Path("configs/test_systems.yaml").read_text())
ccfg = manifest["cost"]
prices = load_prices(ccfg["claude_prices"])
frozen = yaml.safe_load(Path("configs/frontier_frozen.yaml").read_text())["arms"]


def rows(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else None


def record(name):
    p = Path(f"results/runs/{name}.json")
    return json.loads(p.read_text()) if p.exists() else None


out, missing = {}, []
for s in manifest["systems"]:
    sid, kind = s["id"], s["kind"]
    if kind == "claude":
        r = rows(f"results/usage/{s['pred']}.jsonl")
        if r is None:
            missing.append(sid)
            continue
        p = prices[frozen[sid]["model"]]
        billed = [x["usage"] for x in r if x.get("usage")]

        n_abs = len(r)

        def per1k(billed=billed, p=p, n=n_abs, **kw):
            return 1000 * sum(request_cost(u, p, unknown_write_ttl="1h", **kw) for u in billed) / n

        def mean(k, billed=billed):
            return st.mean((u.get(k) or 0) for u in billed)

        lat = record(f"latency_{sid}")
        out[sid] = {"usd_per_1k_batch_cache": per1k(batch=True),
                    "usd_per_1k_sync_cache": per1k(batch=False),
                    "usd_per_1k_sync_nocache": per1k(batch=False, cache=False),
                    "usd_per_1k_batch_nocache": per1k(batch=True, cache=False),
                    "usd_per_1k_sync_measured": lat["metrics"]["sync_cost_per_1k_measured"] if lat else None,
                    "billed_requests": len(billed), "abstracts": len(r),
                    **{f"mean_{k}": mean(k) for k in ("input_tokens", "cache_creation_input_tokens",
                                                      "cache_read_input_tokens", "output_tokens")}}
    elif kind == "encoder_served":
        lat = record("latency_encoder_int8")
        if lat is None:
            missing.append(sid)
            continue
        b = lat["metrics"]["billable_s_per_request"]
        cr = ccfg["cloud_run"]
        out[sid] = {"usd_per_1k": encoder_per_1k(b, cr, cr["vcpu"], cr["gib"]), "billable_s_per_request": b}
    elif kind == "qlora":
        rec = record(s["pred"])
        if rec is None:
            missing.append(sid)
            continue
        out[sid] = {"t4_gpu_s_per_abstract": rec["metrics"]["gpu_s_per_abstract"]}

enc = out.get("encoder_int8", {}).get("usd_per_1k")
if enc:
    for sid, v in out.items():
        if "usd_per_1k_batch_cache" in v:
            v["x_encoder_batch_cache"] = v["usd_per_1k_batch_cache"] / enc
summary = {"prices_checked": ccfg["prices_checked"], "prices_source": ccfg["prices_source"],
           "cloud_run_source": ccfg["cloud_run"]["source"], "systems": out, "missing": missing}
Path("results/runs/cost_test.json").write_text(json.dumps(summary, indent=2))
print(f"{'system':14s} {'batch+cache':>12s} {'sync+cache':>11s} {'sync, no cache':>15s} {'x encoder':>10s}")
for sid, v in out.items():
    if "usd_per_1k_batch_cache" in v:
        print(f"{sid:14s} {v['usd_per_1k_batch_cache']:12.3f} {v['usd_per_1k_sync_cache']:11.3f} "
              f"{v['usd_per_1k_sync_nocache']:15.3f} {v.get('x_encoder_batch_cache', float('nan')):10.0f}")
    elif "usd_per_1k" in v:
        print(f"{sid:14s} {v['usd_per_1k']:12.4f}  (Cloud Run, {v['billable_s_per_request']:.2f} billable s/request)")
    else:
        print(f"{sid:14s} {v['t4_gpu_s_per_abstract']:.1f} T4 GPU-s per abstract")
if missing:
    print("missing (not run yet):", ", ".join(missing))
print("-> results/runs/cost_test.json")
