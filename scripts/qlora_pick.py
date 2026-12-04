"""Apply the QLoRA round-2 rule (EVAL.md): the checkpoint with the best dev pair+type F1 across
rounds 1 and 2; ties go to the earlier round/run, then the earlier epoch. Reads results/runs only.
Usage: python scripts/qlora_pick.py
"""
import json
from pathlib import Path

TAGS = ("base", "r2a", "r2b")                   # round 1, then round 2 runs A and B
rows = []
for tag in TAGS:
    p = Path(f"results/runs/qlora_dev_{tag}_s13.json")
    if not p.exists():
        print(f"{tag}: no dev record yet")
        continue
    m = json.loads(p.read_text())["metrics"]
    for k, v in m.items():
        if k.startswith("dev_f1_epoch"):
            rows.append((v, tag, int(k.removeprefix("dev_f1_epoch"))))
for v, tag, ep in sorted(rows, key=lambda r: (TAGS.index(r[1]), r[2])):
    print(f"{tag:5s} epoch {ep}: dev pair+type F1 {v:.4f}")
# the rule: best dev F1; ties go to the earlier round/run, then the earlier epoch
f1, tag, ep = max(rows, key=lambda r: (round(r[0], 6), -TAGS.index(r[1]), -r[2]))
print(f"\nchosen: qlora_{tag}_s13, epoch {ep}, dev pair+type F1 {f1:.4f}")
