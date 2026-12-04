"""Phase 7: QLoRA fine-tune of the chosen 1-2B decoder on train. Loads train and dev only; never test.

Before training it checks that no example exceeds max_length and that a decoded training prompt equals
the inference prompt for the same document (the Done-when check). It saves one adapter checkpoint per
epoch; scripts/eval_qlora.py then picks the best epoch on dev.

Writes
  <out>/<run>/checkpoint-*/      LoRA adapter per epoch (small; the base model is not copied)
  <out>/<run>/run_config.json    everything eval_qlora.py needs: model, template, stop tokens, lengths
  results/runs/qlora_train_<tag>_s<seed>.json + MLflow

Usage:
  python scripts/train_qlora.py --config configs/qlora.yaml --seed 13 \
      --root /kaggle/input/datasets/alanzee/biored-re-splits --out /kaggle/working/qlora [--limit 16 --epochs 1]
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from datasets import Dataset
from transformers import set_seed
from trl import SFTTrainer

from biored.data import allowed_type_pairs, load_config, load_splits
from biored.models.qlora import (
    boundary_report,
    load_model,
    load_tokenizer,
    lora_config,
    prompt_text,
    sft_config,
    stop_token_ids,
    to_example,
    upcast_trainable,
)
from biored.track import log_run

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/qlora.yaml")
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--out", default="artifacts/qlora")
ap.add_argument("--epochs", type=float, default=None, help="overrides the config (smoke tests)")
ap.add_argument("--limit", type=int, default=None, help="first N train docs (smoke test, not logged)")
args = ap.parse_args()

cfg = yaml.safe_load(open(args.config))
if args.epochs is not None:
    cfg["epochs"] = args.epochs
kwargs = cfg.get("chat_template_kwargs") or {}
order = cfg.get("answer_order", "type")       # round 2: "type" (round 1) or "text"
trust = cfg.get("trust_remote_code", False)
set_seed(args.seed)

paths = load_config(args.data_config, args.root)
splits = load_splits({s: paths[s] for s in ("train", "dev")})        # test is never loaded
train, dev = splits["train"], splits["dev"]
eligible = {t for pair in allowed_type_pairs(train) for t in pair}   # same rule as Phases 5 and 6
if args.limit:
    train = train[: args.limit]
system = Path(cfg["system_prompt"]).read_text(encoding="utf-8")
tok = load_tokenizer(cfg["model"], trust)

# 1. examples and the length check: a truncated answer would teach broken JSON
examples = [to_example(d, eligible, system, tok, kwargs, order) for d in train]
lengths = [len(e["input_ids"]) for e in examples]
over = [(e["pmid"], n) for e, n in zip(examples, lengths) if n > cfg["max_length"]]
print(f"{len(examples)} train examples, tokens: max {max(lengths)}, mean {sum(lengths) / len(lengths):.0f}; "
      f"over max_length={cfg['max_length']}: {len(over)}")
if over:
    longest = sorted(over, key=lambda x: -x[1])[:3]
    sys.exit(f"raise max_length in {args.config} (run scripts/qlora_lengths.py); longest: {longest}")

# 2. training text vs inference text, on a train and a dev document
for d in (train[0], dev[0]):
    rep = boundary_report(tok, to_example(d, eligible, system, tok, kwargs, order),
                          prompt_text(tok, d, eligible, system, kwargs))
    print(f"PMID {d.pmid}: training prompt == inference prompt: {rep['match']}\n"
          f"  ends {rep['train_tail']!r}\n  answer starts {rep['answer_starts']!r}")
    if not rep["match"]:
        sys.exit("training and inference prompts differ; fix the chat template kwargs first")

# 3. model, adapter and trainer
name = f"qlora_{cfg.get('tag', 'base')}_s{args.seed}" + ("_limit" if args.limit else "")
out = Path(args.out) / name
if list(out.glob("checkpoint-*")):
    sys.exit(f"{out} already has checkpoints from an earlier run; delete the folder or use another --out")
model = load_model(cfg["model"], quantize=True, trust_remote_code=trust)
ds = Dataset.from_list([{"input_ids": e["input_ids"], "labels": e["labels"]} for e in examples])
if args.limit:
    cfg["logging_steps"] = 1                      # a dry run may take a single optimizer step
trainer = SFTTrainer(model=model, args=sft_config(cfg, str(out), args.seed), train_dataset=ds,
                     peft_config=lora_config(cfg), processing_class=tok)
n_trainable = upcast_trainable(trainer.model)

# the loss must see the answer only: labels as built above, prompt masked
prepared = trainer.train_dataset
for i in range(min(len(prepared), 8)):
    assert prepared[i]["labels"] == examples[i]["labels"], "TRL changed the labels; check the TRL version"
print(f"model {cfg['model']} ({type(model).__name__}), answer order {order}, trainable params {n_trainable:,}, "
      f"{len(examples)} examples x {cfg['epochs']} epochs, {cfg['batch_size'] * cfg['grad_accum']} per step")

# 4. train; one checkpoint per epoch
if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()
t0 = time.time()
trainer.train()
minutes = (time.time() - t0) / 60
losses = [h["loss"] for h in trainer.state.log_history if "loss" in h] or [float("nan")]
ckpts = sorted((p.name for p in out.glob("checkpoint-*")), key=lambda s: int(s.split("-")[1]))
print(f"trained in {minutes:.1f} min, loss {losses[0]:.3f} -> {losses[-1]:.3f}, checkpoints {ckpts}")
if args.limit:
    raise SystemExit("smoke test, not logged")

# 5. record what inference needs
run_cfg = {**cfg, "answer_order": order, "seed": args.seed, "run": name, "eligible": sorted(eligible),
           "system_sha256": hashlib.sha256(system.encode()).hexdigest()[:12],
           "stop_token_ids": stop_token_ids(tok, examples[0]["end_text"]),
           "checkpoints": {c: i + 1 for i, c in enumerate(ckpts)},          # checkpoint -> epoch
           "train_max_tokens": max(lengths),
           "train_answer_max_tokens": max(e["n_completion"] for e in examples)}
(out / "run_config.json").write_text(json.dumps(run_cfg, indent=2))
metrics = {"train_minutes": minutes, "first_loss": losses[0], "last_loss": losses[-1],
           "steps": trainer.state.global_step, "trainable_params": n_trainable,
           "train_max_tokens": max(lengths)}
if torch.cuda.is_available():
    metrics["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
params = {k: v for k, v in run_cfg.items() if k not in ("smoke", "checkpoints", "eligible")}
log_run(f"qlora_train_{cfg.get('tag', 'base')}_s{args.seed}", {**params, "split": "train"}, metrics)
print("saved", out)
