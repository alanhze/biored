"""Phase 7: print everything EVAL.md needs from the QLoRA run records, and check the Phase 7 files.

Reads only local records (no GPU, no data). Run from the repo root after Step 6:
    python scripts/qlora_report.py [--run qlora_base_s13] [--adapters artifacts/qlora]
"""
import argparse
import glob
import json
import subprocess
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="qlora_base_s13")
ap.add_argument("--adapters", default="artifacts/qlora")
args = ap.parse_args()
tag_seed = args.run.removeprefix("qlora_")


def load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def show(title, rec, keys=None):
    print(f"\n## {title}")
    if rec is None:
        print("MISSING")
        return
    for part in ("params", "metrics"):
        d = rec.get(part, rec if part == "params" and "params" not in rec else {})
        for k, v in d.items():
            if keys is None or k in keys:
                print(f"{part[0]}.{k} = {round(v, 4) if isinstance(v, float) else v}")
    for k in ("git_commit", "commit", "timestamp", "time"):
        if k in rec:
            print(f"{k} = {rec[k]}")


for p in sorted(glob.glob("results/runs/qlora_smoke_*.json")):
    show(f"smoke {Path(p).stem}", load(p))
show("train", load(f"results/runs/qlora_train_{tag_seed}.json"))
show("dev", load(f"results/runs/qlora_dev_{tag_seed}.json"))
cfg = load(f"{args.adapters}/{args.run}/run_config.json")
show("run_config", cfg, keys={"model", "max_length", "max_new_tokens", "gen_batch_size", "train_max_tokens",
                              "train_answer_max_tokens", "checkpoints", "best_checkpoint", "system_sha256",
                              "chat_template_kwargs", "epochs", "lr", "grad_accum"})

print("\n## files")
pred = Path(f"results/preds/qlora_dev_{tag_seed}.jsonl")
print(f"{pred}: {'%d lines' % len(pred.read_text().splitlines()) if pred.exists() else 'MISSING'}")
ckpts = sorted(Path(args.adapters, args.run).glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[1]))
print(f"adapter checkpoints: {[c.name for c in ckpts] or 'MISSING'}")
for f in ["src/biored/models/qlora.py", "src/biored/frontier/prompt.py", "scripts/qlora_lengths.py",
          "scripts/qlora_smoke.py", "scripts/train_qlora.py", "scripts/eval_qlora.py", "configs/qlora.yaml",
          "configs/qlora_system.md", "tests/test_qlora.py", str(pred),
          f"results/runs/qlora_train_{tag_seed}.json", f"results/runs/qlora_dev_{tag_seed}.json"]:
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", f], capture_output=True).returncode == 0
    print(f"{'committed' if tracked else 'NOT COMMITTED':14s} {f}")
dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
print(f"\nuncommitted changes:\n{dirty or '(none)'}")