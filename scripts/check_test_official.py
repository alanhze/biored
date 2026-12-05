"""Phase 8 cross-check: NCBI's official BC8 script on the part of the test gold it can read.

The official script crashes on test relations whose IDs no mention carries (the 10 "-" arguments and
the 3 IDs with no mention), so this script builds a reduced gold without them. It also writes the
test file's "Organism" mention types as "OrganismTaxon", the loader's reading, so both scorers see
the same entity types. For every system it then requires identical TP/FP/FN from biored.eval and
the official script at all four levels, on that reduced gold.

Headline numbers stay on the full gold (score_test.py); this only shows that the two scorers agree
on test-set predictions, as they did on dev. PubTator files go to results/raw/test_official/.
Writes results/runs/test_scorer_agreement.json. Exit code 1 on any disagreement.
Usage: python scripts/check_test_official.py [--root DIR]
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

from biored.data import load_config
from biored.eval import LEVELS, count_matrix, entity_types, load_preds
from biored.official import run_official, write_pubtator
from biored.testrun import load_test, preds_path

ap = argparse.ArgumentParser()
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
ap.add_argument("--raw", default="results/raw/test_official")
args = ap.parse_args()

test_file = load_config(args.data_config, args.root)["test"][0]
splits, _, _ = load_test(args.data_config, args.root, splits=("test",))
docs = splits["test"]
types = entity_types(docs)
raw = Path(args.raw)
raw.mkdir(parents=True, exist_ok=True)

template = raw / "template.pubtator"
lines = []
for line in Path(test_file).read_text(encoding="utf-8").splitlines():
    f = line.split("\t")
    if len(f) >= 6 and f[1].isdigit() and f[2].isdigit() and f[4] == "Organism":
        f[4] = "OrganismTaxon"
    lines.append("\t".join(f))
template.write_text("\n".join(lines) + "\n", encoding="utf-8")

reduced = {d.pmid: [r for r in d.relations if r.e1 in d.entities and r.e2 in d.entities] for d in docs}
dropped = sum(len(d.relations) for d in docs) - sum(len(v) for v in reduced.values())
gold_file = raw / "gold_reduced.pubtator"
write_pubtator(template, reduced, gold_file)
print(f"reduced gold: {dropped} relations without a mention on one side removed")

man = yaml.safe_load(Path("configs/test_systems.yaml").read_text())
summary, failures = {"dropped_gold_relations": dropped, "systems": {}}, []
for s in man["systems"]:
    path = preds_path(s["pred"])
    if not path.exists():
        print(f"{s['id']:18s} no predictions, skipped")
        continue
    pred = load_preds(path)
    out = raw / f"{s['id']}.pubtator"
    write_pubtator(template, pred, out)
    official = run_official(gold_file, out)
    row = {}
    for lvl in LEVELS:
        mine = [int(x) for x in count_matrix(reduced, pred, lvl, types).sum(0)]
        theirs = [official[lvl][k] for k in ("tp", "fp", "fn")]
        row[lvl] = {"check": mine, "official": theirs}
        if mine != theirs:
            failures.append(f"{s['id']} {lvl}: check {mine} vs official {theirs}")
    summary["systems"][s["id"]] = row
    agree = all(v["check"] == v["official"] for v in row.values())
    print(f"{s['id']:18s} pair+type tp/fp/fn {'/'.join(map(str, row['pair_type']['check']))}  "
          f"{'agree' if agree else 'MISMATCH'}")

summary["failures"] = failures
Path("results/runs/test_scorer_agreement.json").write_text(json.dumps(summary, indent=2))
print("\n" + ("SCORERS AGREE ON TEST" if not failures else "FAILED:\n  " + "\n  ".join(failures)))
sys.exit(1 if failures else 0)
