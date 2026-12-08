"""Phase 10: does a running API give the same answers as the int8 model run here, on all of dev?

For each dev abstract, compares the live /extract answer with serving/app.py's extract() run in
this process on the same int8 model. Reports how many abstracts get the same relations (type and
novelty, scores ignored), the largest score difference, and dev pair+type F1 both ways. Dev only.
Usage: python serving/compare_dev.py --url $URL [--art artifacts/serve]
"""
import argparse
import importlib.util
import os

import httpx

from biored.data import Relation
from biored.eval import entity_types, score
from biored.testrun import load_test

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--art", default="artifacts/serve")
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
args = ap.parse_args()

os.environ["BIORED_ART"] = args.art
spec = importlib.util.spec_from_file_location("serving_app", "serving/app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)
splits, _, _ = load_test(args.data_config, args.root, splits=("dev",))
dev = splits["dev"]
gold, types = {d.pmid: list(d.relations) for d in dev}, entity_types(dev)
client = httpx.Client(timeout=300)


def rels(answer):
    return {(r["entity1_id"], r["entity2_id"]): r for r in answer["relations"]}


here, live, same, max_diff, shown = {}, {}, 0, 0.0, False
for d in dev:
    req = app.ExtractIn(text=d.text, entities=[
        {"id": e.id, "type": e.type, "mentions": [{"start": m.start, "end": m.end} for m in e.mentions]}
        for e in d.entities.values()])
    a = rels(app.extract(req))
    r = client.post(args.url.rstrip("/") + "/extract", content=req.model_dump_json(),
                    headers={"content-type": "application/json"})
    r.raise_for_status()
    b = rels(r.json())
    here[d.pmid] = [Relation(k[0], k[1], v["type"], v["novel"]) for k, v in a.items()]
    live[d.pmid] = [Relation(k[0], k[1], v["type"], v["novel"]) for k, v in b.items()]
    if set(here[d.pmid]) == set(live[d.pmid]):
        same += 1
    elif not shown:
        shown = True
        print(f"first difference, dev {d.pmid}:")
        for k in sorted(set(a) | set(b)):
            x, y = a.get(k), b.get(k)
            if not x or not y or (x["type"], x["novel"]) != (y["type"], y["novel"]):
                print(f"  {k}: here {x and (x['type'], round(x['score'], 4))}  live {y and (y['type'], round(y['score'], 4))}")
    for k in set(a) & set(b):
        max_diff = max(max_diff, abs(a[k]["score"] - b[k]["score"]))

f_here = score(gold, here, types)["micro_f1_pair_type"]
f_live = score(gold, live, types)["micro_f1_pair_type"]
print(f"same relations on {same} of {len(dev)} dev abstracts; largest score difference {max_diff:.4f}")
print(f"dev pair+type F1: int8 here {f_here:.4f}, live service {f_live:.4f} (difference {f_live - f_here:+.4f})")