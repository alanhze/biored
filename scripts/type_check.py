"""Type accuracy on the gold pairs a system found, on dev (QLoRA round 2 diagnosis).

For each prediction file: of the gold Association / Positive_Correlation / Negative_Correlation
pairs it predicted, the share with the right type, and where Positive_Correlation pairs were
labelled Association, by entity pair. Dev only.
Usage: python scripts/type_check.py results/preds/qlora_dev_base_s13.jsonl [more files]
"""
import sys
from collections import Counter

from biored.data import load_config, load_splits
from biored.eval import load_preds, pair_key

SHORT = {"ChemicalEntity": "Chem", "DiseaseOrPhenotypicFeature": "Disease",
         "GeneOrGeneProduct": "Gene", "SequenceVariant": "Variant"}
dev = load_splits({"dev": load_config("configs/data.yaml", None)["dev"]})["dev"]
for path in sys.argv[1:]:
    pred, found, right, pos_as_assoc = load_preds(path), Counter(), Counter(), Counter()
    for d in dev:
        g = {pair_key(r): r.type for r in d.relations}
        for r in pred.get(d.pmid, []):
            k = pair_key(r)
            if k in g:
                found[g[k]] += 1
                right[g[k]] += g[k] == r.type
                if g[k] == "Positive_Correlation" and r.type == "Association":
                    pos_as_assoc["-".join(sorted(SHORT.get(d.entities[x].type, "?") for x in k))] += 1
    print(path.split("/")[-1])
    for t in ("Association", "Positive_Correlation", "Negative_Correlation"):
        print(f"  {t:22s} found {found[t]:4d}  right type {right[t] / max(found[t], 1):.0%}")
    print("  Positive -> Association by entity pair:", dict(pos_as_assoc.most_common()))
