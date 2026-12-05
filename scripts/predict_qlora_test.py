"""Phase 8: QLoRA test answers on a Kaggle T4, with the checkpoint chosen on dev.

Uses the best_checkpoint recorded in <ckpt-root>/<run>/run_config.json by eval_qlora.py and the
same generation settings: adapter merged into a float16 base, greedy, batches of gen_batch_size,
prompts sorted by length, max_new_tokens from the config. A generation that hits the cap or does
not parse is a failed document (zero predictions). No test score is computed.

Writes results/preds/qlora_test_<tag>_s<seed>.jsonl, results/raw/qlora_test_<tag>_s<seed>.jsonl
(generated text, git-ignored) and a run record with failed/dropped rates and T4 GPU-s per abstract.
Usage (Kaggle):
  python scripts/predict_qlora_test.py --run qlora_base_s13 --ckpt-root /kaggle/input/<phase-7-output>/qlora \
      --root /kaggle/input/datasets/alanzee/biored-re-splits
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel

from biored.models.qlora import (
    load_model,
    load_tokenizer,
    parse_generation,
    prompt_text,
)
from biored.testrun import load_test, write_test_preds

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="qlora_base_s13")
ap.add_argument("--ckpt-root", default="artifacts/qlora")
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

run_dir = Path(args.ckpt_root) / args.run
cfg = json.loads((run_dir / "run_config.json").read_text())
best = cfg.get("best_checkpoint")
if not best:
    sys.exit(f"{run_dir}/run_config.json has no best_checkpoint; run eval_qlora.py on dev first")
system = Path(cfg["system_prompt"]).read_text(encoding="utf-8")
if hashlib.sha256(system.encode()).hexdigest()[:12] != cfg["system_sha256"]:
    sys.exit(f"{cfg['system_prompt']} changed since training (sha256 {cfg['system_sha256']})")
kwargs = cfg.get("chat_template_kwargs") or {}
trust = cfg.get("trust_remote_code", False)
eligible = set(cfg["eligible"])
gpu = torch.cuda.is_available()

splits, _, _ = load_test(args.data_config, args.root, splits=("test",))
test = splits["test"]
tok = load_tokenizer(cfg["model"], trust)
tok.padding_side = "left"
prompts = {d.pmid: prompt_text(tok, d, eligible, system, kwargs) for d in test}
order = sorted(test, key=lambda d: len(tok(prompts[d.pmid], add_special_tokens=False)["input_ids"]))
bs, max_new, stops = cfg["gen_batch_size"], cfg["max_new_tokens"], cfg["stop_token_ids"]

print(f"{best} (epoch {cfg['checkpoints'].get(best, '?')}), {len(test)} test abstracts, batch {bs}")
base = load_model(cfg["model"], quantize=False, trust_remote_code=trust)
model = PeftModel.from_pretrained(base, str(run_dir / best)).merge_and_unload()
model.eval()
model.config.use_cache = True

pred, rows = {}, []
failed = dropped = kept = hit_max = n_new = 0
if gpu:
    torch.cuda.synchronize()
t0 = time.time()
for i in range(0, len(order), bs):
    chunk = order[i:i + bs]
    enc = tok([prompts[d.pmid] for d in chunk], add_special_tokens=False, padding=True,
              return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, eos_token_id=stops,
                             pad_token_id=tok.pad_token_id)
    new = out[:, enc["input_ids"].shape[1]:]
    for d, ids in zip(chunk, new):
        n = int((ids != tok.pad_token_id).sum())
        stopped = bool(torch.isin(ids, torch.tensor(stops, device=ids.device)).any())
        text = tok.decode(ids, skip_special_tokens=True)
        rels, info = parse_generation(text, d, eligible)
        pred[d.pmid] = rels
        failed += info["failed"]
        dropped += info["dropped"]
        kept += len(rels)
        hit_max += not stopped
        n_new += n
        rows.append({"pmid": d.pmid, "new_tokens": n, "stopped": stopped, **info, "text": text})
    print(f"  {min(i + bs, len(order))}/{len(order)} docs, {time.time() - t0:.0f}s", flush=True)
if gpu:
    torch.cuda.synchronize()
secs = time.time() - t0

name = args.run.replace("qlora_", "qlora_test_")
raw = Path(f"results/raw/{name}.jsonl")
raw.parent.mkdir(parents=True, exist_ok=True)
raw.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
ops = {"failed_rate": failed / len(test), "dropped_rate": dropped / max(kept + dropped, 1),
       "hit_max_new_tokens": hit_max, "gpu_s_per_abstract": secs / len(test),
       "new_tokens_per_abstract": n_new / len(test)}
write_test_preds(name, pred, test,
                 {"model": cfg["model"], "seed": cfg["seed"], "checkpoint": best,
                  "epoch": cfg["checkpoints"].get(best), "merged_fp16": True, "gen_batch_size": bs,
                  "max_new_tokens": max_new, "system_sha256": cfg["system_sha256"],
                  "gpu": torch.cuda.get_device_name(0) if gpu else "cpu"}, ops, force=args.force)
print(f"failed {ops['failed_rate']:.3f}, dropped {ops['dropped_rate']:.3f}, hit cap {hit_max}, "
      f"{ops['gpu_s_per_abstract']:.1f} GPU-s/abstract")
