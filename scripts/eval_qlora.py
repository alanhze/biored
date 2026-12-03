"""Phase 7: generate dev answers for every epoch checkpoint, keep the best by dev micro-F1 (pair + type).

Each checkpoint's adapter is merged into a float16 copy of the base model (faster than generating with
the 4-bit model), then all dev abstracts are generated greedily in left-padded batches, sorted by
prompt length. Answers are parsed with Claude's rules (parse_text). Loads train config and dev only.

GPU-seconds per abstract = generation wall time on the T4 for the whole dev set / number of abstracts,
at gen_batch_size, excluding model loading. It is the QLoRA model's cost column, labelled as such.

Writes
  results/preds/qlora_dev_<tag>_s<seed>.jsonl     best checkpoint's dev predictions (IDs and labels only)
  results/runs/qlora_dev_<tag>_s<seed>.json        + MLflow: best checkpoint's metrics, F1 per epoch
  results/raw/qlora_dev_<tag>_s<seed>_<ckpt>.jsonl raw generations (git-ignored: may echo abstract text)
  <out>/<run>/run_config.json                      best_checkpoint added, for Phase 8 (--out defaults to
                                                   --ckpt-root; pass a writable folder if the checkpoints
                                                   come from another notebook under /kaggle/input)

Usage:
  python scripts/eval_qlora.py --run qlora_base_s13 --ckpt-root /kaggle/working/qlora \
      --root /kaggle/input/datasets/alanzee/biored-re-splits [--checkpoints checkpoint-64] [--no-merge] [--limit 8]
"""
import argparse
import json
import time
from pathlib import Path

import torch
from peft import PeftModel

from biored.data import load_config, load_splits
from biored.eval import entity_types, save_preds, score, validate_preds
from biored.models.qlora import load_model, load_tokenizer, parse_generation, prompt_text
from biored.track import log_run

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="folder name written by train_qlora.py, e.g. qlora_base_s13")
ap.add_argument("--ckpt-root", default="artifacts/qlora")
ap.add_argument("--out", default=None, help="where the updated run_config.json goes (default: --ckpt-root)")
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
ap.add_argument("--checkpoints", nargs="*", default=None, help="default: every epoch checkpoint")
ap.add_argument("--no-merge", action="store_true", help="generate with the 4-bit model + adapter instead")
ap.add_argument("--limit", type=int, default=None, help="first N dev docs (smoke test, not logged)")
args = ap.parse_args()

run_dir = Path(args.ckpt_root) / args.run
cfg = json.loads((run_dir / "run_config.json").read_text())
kwargs = cfg.get("chat_template_kwargs") or {}
trust = cfg.get("trust_remote_code", False)
eligible = set(cfg["eligible"])
system = Path(cfg["system_prompt"]).read_text(encoding="utf-8")
gpu = torch.cuda.is_available()

dev = load_splits({"dev": load_config(args.data_config, args.root)["dev"]})["dev"]   # test is never loaded
if args.limit:
    dev = dev[: args.limit]
gold, types = {d.pmid: list(d.relations) for d in dev}, entity_types(dev)

tok = load_tokenizer(cfg["model"], trust)
tok.padding_side = "left"
prompts = {d.pmid: prompt_text(tok, d, eligible, system, kwargs) for d in dev}
order = sorted(dev, key=lambda d: len(tok(prompts[d.pmid], add_special_tokens=False)["input_ids"]))
bs, max_new = cfg["gen_batch_size"], cfg["max_new_tokens"]


def generate(model, tag):
    """All dev docs -> (pred, raw rows, stats)."""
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
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                 eos_token_id=cfg["stop_token_ids"], pad_token_id=tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        for d, ids in zip(chunk, new):
            n = int((ids != tok.pad_token_id).sum())
            stopped = bool(torch.isin(ids, torch.tensor(cfg["stop_token_ids"], device=ids.device)).any())
            text = tok.decode(ids, skip_special_tokens=True)
            rels, info = parse_generation(text, d, eligible)
            pred[d.pmid] = rels
            failed += info["failed"]
            dropped += info["dropped"]
            kept += len(rels)
            hit_max += not stopped
            n_new += n
            rows.append({"pmid": d.pmid, "new_tokens": n, "stopped": stopped, **info, "text": text})
        print(f"  {tag}: {min(i + bs, len(order))}/{len(order)} docs, {time.time() - t0:.0f}s", flush=True)
    if gpu:
        torch.cuda.synchronize()
    secs = time.time() - t0
    stats = {"failed_rate": failed / len(dev), "dropped_rate": dropped / max(kept + dropped, 1),
             "hit_max_new_tokens": hit_max, "gpu_s_per_abstract": secs / len(dev),
             "new_tokens_per_abstract": n_new / len(dev), "n_pred": kept}
    return pred, rows, stats


ckpts = args.checkpoints or list(cfg["checkpoints"])
results = {}
for ck in ckpts:
    print(f"{ck} (epoch {cfg['checkpoints'].get(ck, '?')})")
    base = load_model(cfg["model"], quantize=args.no_merge, trust_remote_code=trust)
    model = PeftModel.from_pretrained(base, str(run_dir / ck))
    model = model if args.no_merge else model.merge_and_unload()
    model.eval()
    model.config.use_cache = True
    pred, rows, stats = generate(model, ck)
    validate_preds(pred, dev)
    m = {**score(gold, pred, types), **stats}
    results[ck] = (m, pred)
    raw = Path(f"results/raw/{args.run.replace('qlora_', 'qlora_dev_')}_{ck}.jsonl")
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{ck}: dev F1(type)={m['micro_f1_pair_type']:.4f} pair F1={m['micro_f1_pair']:.4f} "
          f"failed={m['failed_rate']:.3f} dropped={m['dropped_rate']:.3f} hit_max={stats['hit_max_new_tokens']} "
          f"{stats['gpu_s_per_abstract']:.2f} GPU-s/abstract")
    del model, base
    if gpu:
        torch.cuda.empty_cache()

# keep the best checkpoint by dev pair+type F1 (ties: the earlier epoch)
best = max(ckpts, key=lambda c: (round(results[c][0]["micro_f1_pair_type"], 6), -ckpts.index(c)))
m, pred = results[best]
if args.limit:
    raise SystemExit(f"smoke test, not logged (best {best})")
name = args.run.replace("qlora_", "qlora_dev_")
cfg["best_checkpoint"] = best
cfg_out = Path(args.out or args.ckpt_root) / args.run
cfg_out.mkdir(parents=True, exist_ok=True)
(cfg_out / "run_config.json").write_text(json.dumps(cfg, indent=2))
save_preds(pred, f"results/preds/{name}.jsonl")
per_epoch = {f"dev_f1_epoch{cfg['checkpoints'].get(c, i + 1)}": results[c][0]["micro_f1_pair_type"]
             for i, c in enumerate(ckpts)}
log_run(name, {"model": cfg["model"], "seed": cfg["seed"], "split": "dev", "checkpoint": best,
               "epoch": cfg["checkpoints"].get(best), "merged_fp16": not args.no_merge, "gen_batch_size": bs,
               "max_new_tokens": max_new, "chat_template_kwargs": kwargs, "system_prompt": cfg["system_prompt"],
               "system_sha256": cfg["system_sha256"], "gpu": torch.cuda.get_device_name(0) if gpu else "cpu"},
        {**m, **per_epoch, "best_epoch": cfg["checkpoints"].get(best, 0)})
print(f"best {best}: dev F1(type)={m['micro_f1_pair_type']:.4f}; saved results/preds/{name}.jsonl")
