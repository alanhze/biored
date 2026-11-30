"""Phase 7: QLoRA fine-tune of a 1-2B decoder to write the JSON answer Claude writes, then pick the
epoch on dev. Loads train and dev only; never touches test.

Usage (Kaggle, GPU T4, internet on):
  # smoke test, once per candidate model: load in 4-bit, 20 steps on the longest examples, 1 answer
  python scripts/train_qlora.py --root /kaggle/input/datasets/alanzee/biored-re-splits --model Qwen/Qwen3-1.7B --smoke
  # full run: 3 epochs, one adapter per epoch, epoch chosen by dev micro-F1 (pair + type)
  python scripts/train_qlora.py --root /kaggle/input/datasets/alanzee/biored-re-splits --model Qwen/Qwen3-1.7B

Writes
  <out>/<run>/checkpoint-*/     one adapter per epoch
  <out>/<run>/best/             chosen adapter + run_config.json (Phase 8 generates test answers from it)
  results/preds/<run>.jsonl     dev predictions of the chosen epoch (IDs and labels only)
  results/runs/<run>.json       log_run record (+ MLflow); smoke tests log results/runs/qlora_smoke_<model>.json
"""
import argparse
import gc
import hashlib
import json
import math
import shutil
import statistics as st
import sys
import time
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from biored.data import allowed_type_pairs, load_config, load_splits
from biored.eval import entity_types, save_preds, score, validate_preds
from biored.models.qlora import generate, inference_text, to_example, token_lengths
from biored.track import log_run

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None, help="data folder, e.g. the Kaggle dataset path")
ap.add_argument("--prompt", default=None, help="system prompt file (default: the frozen frontier prompt)")
ap.add_argument("--no-system", action="store_true",
                help="no system prompt; fallback only if the full prompt does not fit in T4 memory")
ap.add_argument("--out", default="/kaggle/working/qlora")
ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--max-length", type=int, default=None, help="default: longest train example, rounded up")
ap.add_argument("--max-new-tokens", type=int, default=None, help="default: 1.25 x longest train answer")
ap.add_argument("--gen-batch", type=int, default=8)
ap.add_argument("--smoke", action="store_true", help="20 training steps + one answer; nothing saved")
ap.add_argument("--skip-train", action="store_true", help="only pick the epoch from existing checkpoints")
args = ap.parse_args()

# Data: train and dev only, through the same loader as every other model
paths = load_config(args.data_config, args.root)
splits = load_splits({s: paths[s] for s in ("train", "dev")})       # test is never loaded
train, dev = splits["train"], splits["dev"]
eligible = {t for pair in allowed_type_pairs(train) for t in pair}
prompt_file = args.prompt or yaml.safe_load(Path("configs/frontier_frozen.yaml").read_text())["prompt"]
system = "" if args.no_system else Path(prompt_file).read_text(encoding="utf-8")
short = args.model.split("/")[-1].lower()
name = f"qlora_dev_{short}{'_nosys' if args.no_system else ''}_s{args.seed}"
run_dir = Path(args.out) / name

# Lengths: no example may be truncated, and no dev answer should hit max_new_tokens
tok = AutoTokenizer.from_pretrained(args.model)
lens = token_lengths(tok, train, eligible, system)
dev_lens = token_lengths(tok, dev, eligible, system)
full, ans, dev_ans = [n for n, _ in lens], [a for _, a in lens], [a for _, a in dev_lens]
max_length = args.max_length or 64 * math.ceil(max(full) / 64)
max_new = args.max_new_tokens or 64 * math.ceil(1.25 * max(ans) / 64)
print(f"system prompt: {'none' if not system else prompt_file} ({len(tok(system)['input_ids']) if system else 0} tokens)")
print(f"train prompt+answer tokens: median {st.median(full):.0f}, max {max(full)} -> max_length {max_length}")
print(f"answer tokens: train median {st.median(ans):.0f} max {max(ans)}, dev max {max(dev_ans)} "
      f"-> max_new_tokens {max_new}")
too_long = sum(n > max_length for n in full)
if too_long:
    raise SystemExit(f"{too_long} train examples exceed max_length={max_length}: a truncated answer teaches broken JSON")
if max(dev_ans) > max_new:
    print(f"WARNING: {sum(a > max_new for a in dev_ans)} dev gold answers are longer than max_new_tokens")


def load_4bit():
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    # torch_dtype: T4 has no bfloat16; without it, transformers 5 keeps the checkpoint's bf16 for
    # the layers that are not quantized
    return AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb,
                                                torch_dtype=torch.float16, device_map={"": 0})


def first_loss_token(row):
    if "labels" in row:                                   # TRL >= 1.x folds the mask into labels
        return next(i for i, x in enumerate(row["labels"]) if x != -100)
    return row["completion_mask"].index(1)                # older TRL keeps completion_mask


def peak_gb():
    return torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0


info_path = run_dir / "train_info.json"
if not args.skip_train:
    docs = train
    if args.smoke:        # the 320 longest = exactly 20 steps of 16, so the longest one is always seen
        docs = [train[i] for i in sorted(range(len(train)), key=lambda i: -full[i])[:20 * 16]]
    ds = Dataset.from_list([to_example(d, eligible, system) for d in docs])
    steps = 20 if args.smoke else args.epochs * math.ceil(len(docs) / 16)
    model = load_4bit()
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")
    cfg = SFTConfig(output_dir=str(run_dir), num_train_epochs=args.epochs, max_steps=steps if args.smoke else -1,
                    per_device_train_batch_size=1, gradient_accumulation_steps=16,
                    learning_rate=2e-4, lr_scheduler_type="cosine",
                    warmup_steps=max(1, round(0.05 * steps)),     # warmup_ratio no longer exists in transformers 5
                    fp16=True, gradient_checkpointing=True, max_length=max_length,
                    logging_steps=5 if args.smoke else 10, save_strategy="no" if args.smoke else "epoch",
                    report_to="none", seed=args.seed)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, peft_config=lora, processing_class=tok)
    # TRL casts LoRA weights to bf16 for 4-bit models; fp16 training on a T4 needs them in fp32
    # (the optimizer is created inside train(), so it picks up the fp32 weights)
    for p in trainer.model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    # Training and inference must see the same text just before the JSON (incl. empty thinking tags)
    row = trainer.train_dataset[0]
    text = tok.decode(row["input_ids"])
    before = text[:text.rfind('{"relations"')]          # rfind: the system prompt also contains one
    infer = inference_text(tok, docs[0], eligible, system)
    trained_on = tok.decode(row["input_ids"][first_loss_token(row):])
    print(f"training text before the JSON ...{before[-60:]!r}\ninference prompt ends with    ...{infer[-60:]!r}"
          f"\nloss starts at {trained_on[:40]!r}")
    if before != infer or '{"relations"' not in trained_on:
        raise SystemExit("training and inference text differ before the answer: fix this before training")
    if max(len(x) for x in trainer.train_dataset["input_ids"]) > max_length:
        raise SystemExit("an example was truncated")

    t0 = time.time()
    trainer.train()
    secs = time.time() - t0
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    print(f"{steps} steps in {secs:.0f}s ({secs / steps:.1f} s/step), peak GPU {peak_gb():.1f} GB, "
          f"losses {[round(x, 3) for x in losses]}")

    if args.smoke:
        doc = max(dev, key=lambda d: len(d.entities))                 # longest answer to write
        pred, stats = generate(trainer.model, tok, [doc], eligible, system, max_new, batch_size=1)
        full_steps = args.epochs * math.ceil(len(train) / 16)
        print(f"one answer in {stats['gpu_seconds']:.1f}s: failed={stats['failed']} kept={stats['kept']} "
              f"dropped={stats['dropped']} hit_max={stats['hit_max']}")
        print(f"full run estimate: <= {secs / steps * full_steps / 60:.0f} min training "
              f"(these were the longest examples) + dev generation per epoch")
        log_run(f"qlora_smoke_{short}", {"model": args.model, "steps": steps, "max_length": max_length,
                                         "system": prompt_file if system else "none", "split": "dev"},
                {"s_per_step": secs / steps, "peak_gpu_gb": peak_gb(), "final_loss": losses[-1] if losses else -1,
                 "gen_seconds_one_answer": stats["gpu_seconds"], "gen_failed": stats["failed"],
                 "gen_kept": stats["kept"]})
        print("smoke test done")
        sys.exit(0)

    info_path.write_text(json.dumps({"train_minutes": secs / 60, "steps": trainer.state.global_step,
                                     "losses": losses, "peak_gpu_gb": peak_gb()}))
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

# Epoch choice on dev: merge each epoch's adapter into a float16 copy of the base model, generate, score
gold, types = {d.pmid: list(d.relations) for d in dev}, entity_types(dev)
ckpts = sorted(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
if not ckpts:
    raise SystemExit(f"no checkpoints in {run_dir}")
results = []
for ck in ckpts:
    epoch = round(json.loads((ck / "trainer_state.json").read_text())["epoch"])
    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map={"": 0})
    model = PeftModel.from_pretrained(base, str(ck)).merge_and_unload()
    pred, stats = generate(model, tok, dev, eligible, system, max_new, args.gen_batch)
    validate_preds(pred, dev)
    m = score(gold, pred, types)
    results.append({"ckpt": ck, "epoch": epoch, "pred": pred, "stats": stats, "metrics": m})
    print(f"epoch {epoch} ({ck.name}): dev F1(type)={m['micro_f1_pair_type']:.4f} "
          f"failed={stats['failed']} hit_max={stats['hit_max']} dropped={stats['dropped']} "
          f"{stats['gpu_s_per_abstract']:.2f} GPU-s/abstract")
    del base, model
    gc.collect()
    torch.cuda.empty_cache()

best = max(results, key=lambda r: r["metrics"]["micro_f1_pair_type"])      # ties: earliest epoch
stats, n = best["stats"], len(dev)
best_dir = run_dir / "best"
shutil.rmtree(best_dir, ignore_errors=True)
shutil.copytree(best["ckpt"], best_dir, ignore=shutil.ignore_patterns("optimizer.pt", "scheduler.pt", "rng_state*", "scaler.pt"))
(best_dir / "run_config.json").write_text(json.dumps({
    "model": args.model, "checkpoint": best["ckpt"].name, "epoch": best["epoch"],
    "system": prompt_file if system else "none", "max_new_tokens": max_new, "gen_batch": args.gen_batch,
    "eligible": sorted(eligible), "chat_template_kwargs": {"enable_thinking": False}}, indent=2))
save_preds(best["pred"], f"results/preds/{name}.jsonl")

train_info = json.loads(info_path.read_text()) if info_path.exists() else {}
metrics = {**best["metrics"],
           "failed_rate": stats["failed"] / n,
           "dropped_rate": stats["dropped"] / max(stats["kept"] + stats["dropped"], 1),
           "hit_max_rate": stats["hit_max"] / n,
           "gpu_s_per_abstract": stats["gpu_s_per_abstract"],
           "n_pred": sum(len(r) for r in best["pred"].values()),
           "best_epoch": best["epoch"],
           **{f"dev_f1_type_epoch{r['epoch']}": r["metrics"]["micro_f1_pair_type"] for r in results},
           "max_length": max_length, "max_new_tokens": max_new,
           "train_minutes": train_info.get("train_minutes", -1), "peak_gpu_gb": train_info.get("peak_gpu_gb", -1)}
params = {"model": args.model, "method": "qlora", "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
          "target_modules": "all-linear", "epochs": args.epochs, "lr": 2e-4, "batch": "1x16", "fp16": True,
          "system": prompt_file if system else "none",
          "system_sha": hashlib.sha256(system.encode()).hexdigest()[:12], "few_shot": 0,
          "gen_batch": args.gen_batch, "decoding": "greedy", "chosen_checkpoint": best["ckpt"].name,
          "seed": args.seed, "split": "dev", "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
log_run(name, params, metrics)
print(f"chosen epoch {best['epoch']}: dev F1(type)={metrics['micro_f1_pair_type']:.4f} "
      f"novelty F1={metrics['micro_f1_pair_type_novelty']:.4f} macro={metrics['macro_f1_type']:.4f} "
      f"failed={metrics['failed_rate']:.1%} dropped={metrics['dropped_rate']:.1%} "
      f"{metrics['gpu_s_per_abstract']:.2f} T4 GPU-s/abstract -> {best_dir}")