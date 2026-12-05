"""Phase 8: one frozen Claude arm on the 400 test abstracts, through the Message Batches API.

1. Freeze check: the arm's prompt hash, recomputed exactly as Phase 5 did, must equal
   configs/frontier_frozen.yaml, and the frozen files must match the frontier-freeze tag.
2. Priming: a one-request batch writes the system prompt to the 1-hour cache. The other 399
   requests go out once it ends, so they can read the cache (cache_1h is set here, at run time;
   Phase 5 hashed the arm without it, so the freeze still holds).
3. Retry rule, fixed before the run: an item that errored, expired or was canceled is sent again,
   at most twice more. A succeeded item is final whatever it contains. Refusals and max_tokens
   stops are failed documents and score as zero predictions; nothing is retried because an answer
   looks bad.
4. Parse, validate, write results/preds/frontier_test_<arm>.jsonl and per-abstract usage rows to
   results/usage/frontier_test_<arm>.jsonl (IDs and numbers only). No score is printed.

Resumable: batch IDs and raw results live in results/raw/frontier_test_<arm>/ (git-ignored; the raw
answers can include thinking text). Re-run the same command after an interruption.

Usage: python scripts/run_frontier_test.py --arm haiku-on [--root DIR] [--poll 60] [--dry-run]
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import anthropic

from biored.cost import load_prices, request_cost
from biored.frontier.freeze import TAG, frozen_arm, frozen_files, unchanged_since_tag
from biored.frontier.prompt import build_params, parse
from biored.testrun import load_test, write_test_preds

MAX_SENDS = 3          # the first send plus two retries

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True)
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
ap.add_argument("--poll", type=int, default=60, help="seconds between status checks")
ap.add_argument("--dry-run", action="store_true", help="checks and request sizes only; sends nothing")
ap.add_argument("--force", action="store_true", help="overwrite an existing prediction file (see testrun.py)")
args = ap.parse_args()

arm, system, phash = frozen_arm(args.arm)
ok, diff = unchanged_since_tag(frozen_files())
if not ok:
    sys.exit(f"frozen files differ from {TAG}:\n{diff}")
run_arm = {**arm, "cache_1h": True}

splits, _, eligible = load_test(args.data_config, args.root)
train, docs = splits["train"], splits["test"]
by_id = {d.pmid: d for d in docs}
name = f"frontier_test_{args.arm}"
raw_dir = Path("results/raw") / name
state_path, results_path = raw_dir / "state.json", raw_dir / "results.jsonl"


def params(d):
    return build_params(run_arm, d, train, system, eligible)


if args.dry_run:
    sizes = sorted(len(json.dumps(params(d))) for d in docs)
    print(f"{args.arm} [{phash}] ok: {len(docs)} requests, JSON size median {sizes[len(sizes) // 2]:,} "
          f"max {sizes[-1]:,} bytes; first custom_id {docs[0].pmid}")
    sys.exit(0)

client = anthropic.Anthropic(max_retries=6)
raw_dir.mkdir(parents=True, exist_ok=True)
state = json.loads(state_path.read_text()) if state_path.exists() else {"arm": args.arm, "hash": phash,
                                                                         "batches": []}
if state["hash"] != phash:
    sys.exit(f"{state_path} was written for hash {state['hash']}; this run has {phash}. Stop and investigate.")


def save_state():
    state_path.write_text(json.dumps(state, indent=2))


def submit(chunk, kind):
    attempt = 1 + sum(b["custom_ids"].count(chunk[0].pmid) for b in state["batches"])
    batch = client.messages.batches.create(
        requests=[{"custom_id": d.pmid, "params": params(d)} for d in chunk])
    state["batches"].append({"id": batch.id, "kind": kind, "attempt": attempt,
                             "custom_ids": [d.pmid for d in chunk], "collected": False,
                             "created": time.strftime("%Y-%m-%dT%H:%M:%S")})
    save_state()                                   # saved at once: a crash must not resend it
    print(f"submitted {kind} batch {batch.id}: {len(chunk)} requests")


def wait_and_collect(b):
    while True:
        info = client.messages.batches.retrieve(b["id"])
        if info.processing_status == "ended":
            break
        c = info.request_counts
        print(f"  {b['id']}: processing={c.processing} succeeded={c.succeeded} errored={c.errored} "
              f"[{time.strftime('%H:%M:%S')}]", flush=True)
        time.sleep(args.poll)
    got = []                                       # written only once complete: a crash re-collects
    for res in client.messages.batches.results(b["id"]):
        row = {"custom_id": res.custom_id, "batch_id": b["id"], "type": res.result.type}
        if res.result.type == "succeeded":
            row["message"] = res.result.message.model_dump(mode="json")
        else:
            err = getattr(res.result, "error", None)
            row["error"] = err.model_dump(mode="json") if hasattr(err, "model_dump") else str(err)
        got.append(json.dumps(row) + "\n")
    with open(results_path, "a", encoding="utf-8") as f:
        f.writelines(got)
    b["collected"] = True
    save_state()
    print(f"collected {b['id']}")


def load_results():
    rows = [json.loads(x) for x in results_path.read_text(encoding="utf-8").splitlines()] \
        if results_path.exists() else []
    return {r["custom_id"]: r for r in rows if r["type"] == "succeeded"}, rows


while True:
    for b in state["batches"]:
        if not b["collected"]:
            wait_and_collect(b)
    done, _ = load_results()
    sends = Counter(cid for b in state["batches"] for cid in b["custom_ids"])
    if not state["batches"]:
        submit(docs[:1], "prime")
        continue
    unsent = [d for d in docs if sends[d.pmid] == 0]
    if unsent:
        submit(unsent, "main")
        continue
    retry = [d for d in docs if d.pmid not in done and sends[d.pmid] < MAX_SENDS]
    if retry:
        submit(retry, "retry")
        continue
    break


class _Msg:
    """The stored message dict, shaped like an SDK Message for parse()."""

    def __init__(self, m):
        self.stop_reason = m.get("stop_reason")
        self.content = [SimpleNamespace(type=b.get("type"), text=b.get("text")) for b in m.get("content") or []]
        usage = m.get("usage") or {}
        self.usage = SimpleNamespace(model_dump=lambda: usage)


done, all_rows = load_results()
sends = Counter(cid for b in state["batches"] for cid in b["custom_ids"])
prices = load_prices()[arm["model"]]
pred, usage_rows, tok = {}, [], Counter()
stops, cost = Counter(), 0.0
failed = dropped = kept = 0
for d in docs:
    row = done.get(d.pmid)
    if row is None:
        last = [r for r in all_rows if r["custom_id"] == d.pmid]
        rels = []
        info = {"failed": True, "dropped": 0, "stop_reason": None, "usage": None,
                "error": last[-1]["type"] if last else "never sent"}
    else:
        rels, info = parse(_Msg(row["message"]), d, eligible)
        u = info["usage"]
        for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
            tok[k] += u.get(k) or 0
        cost += request_cost(u, prices, batch=True, unknown_write_ttl="1h")
    stops[info.get("stop_reason") or info.get("error")] += 1
    pred[d.pmid] = rels
    failed += info["failed"]
    dropped += info.get("dropped", 0)
    kept += len(rels)
    usage_rows.append({"pmid": d.pmid, "sends": sends[d.pmid], "stop_reason": info.get("stop_reason"),
                       "error": info.get("error"), "failed": info["failed"], "dropped": info.get("dropped", 0),
                       "kept": len(rels), "usage": info.get("usage")})

usage_path = Path("results/usage") / f"{name}.jsonl"
usage_path.parent.mkdir(parents=True, exist_ok=True)
usage_path.write_text("".join(json.dumps(r) + "\n" for r in usage_rows), encoding="utf-8")
print(f"stop reasons: {dict(stops)}")
ops = {"failed_rate": failed / len(docs), "failed_docs": failed,
       "refusals": stops["refusal"], "max_tokens_stops": stops["max_tokens"],
       "never_succeeded": sum(d.pmid not in done for d in docs),
       "resent_items": sum(n - 1 for n in sends.values()),
       "dropped_rate": dropped / max(kept + dropped, 1), "cost_batch_usd": cost,
       **{f"tok_{k}": v for k, v in tok.items()}}
write_test_preds(name, pred, docs,
                 {"arm": args.arm, **{k: v for k, v in arm.items()}, "prompt_hash": phash, "batch": True,
                  "cache_1h": True, "batch_ids": ",".join(b["id"] for b in state["batches"])},
                 ops, force=args.force)
print(f"failed {failed}/{len(docs)} (refusals {stops['refusal']}), dropped {dropped}, kept {kept}, "
      f"batch cost ${cost:.2f}")
