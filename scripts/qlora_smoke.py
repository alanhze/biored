"""Phase 7 smoke test for one candidate model on a Kaggle T4: load in 4-bit, train 20 steps, generate.

Run it once per candidate (one process each, so GPU memory is freed between models), then once with
--summary to apply the decision rule in configs/qlora.yaml. Loads train and dev only.
Writes results/runs/qlora_smoke_<model>.json (+ MLflow). Nothing is saved from the 20 steps.

Usage:
  python scripts/qlora_smoke.py --model Qwen/Qwen3.5-2B --root /kaggle/input/datasets/alanzee/biored-re-splits
  python scripts/qlora_smoke.py --summary
"""
import argparse
import glob
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/qlora.yaml")
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
ap.add_argument("--model", default=None)
ap.add_argument("--trust-remote-code", action="store_true")
ap.add_argument("--summary", action="store_true", help="compare the recorded smoke runs and pick a model")
args = ap.parse_args()
cfg = yaml.safe_load(open(args.config))
smoke = cfg["smoke"]


def slug(model_id):
    return model_id.replace("/", "__")


if args.summary:
    runs = {}
    for p in glob.glob("results/runs/qlora_smoke_*.json"):
        r = json.load(open(p))
        runs[r["params"]["model"]] = r["metrics"]
    ref = runs.get(smoke["reference"])
    if ref is None or not ref.get("passed"):
        sys.exit(f"reference {smoke['reference']} has no passing smoke run; run it first")
    chosen = None
    print(f"{'model':32s} load train gen  s/step  gen s/abstract  peak GB  slowdown  verdict")
    for c in smoke["candidates"]:
        m = runs.get(c["id"])
        if m is None:
            print(f"{c['id']:32s} not run")
            continue
        slow = max(m.get("s_per_step", math.inf) / ref["s_per_step"],
                   m.get("gen_s_per_abstract", math.inf) / ref["gen_s_per_abstract"]) if m.get("passed") else math.inf
        ok = bool(m.get("passed")) and slow <= smoke["max_slowdown"]
        verdict = "chosen" if ok and chosen is None else ("pass" if ok else "fail")
        chosen = chosen or (c["id"] if ok else None)
        print(f"{c['id']:32s} {int(m.get('load_ok', 0)):4d} {int(m.get('train_ok', 0)):5d} {int(m.get('gen_ok', 0)):3d}"
              f"  {m.get('s_per_step', float('nan')):6.2f}  {m.get('gen_s_per_abstract', float('nan')):14.1f}"
              f"  {m.get('peak_gb', float('nan')):7.1f}  {slow:8.2f}  {verdict}")
    print(f"\nchosen: {chosen}  -> set `model:` in {args.config} and record the table in EVAL.md")
    sys.exit(0)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from transformers import set_seed  # noqa: E402
from trl import SFTTrainer  # noqa: E402

from biored.data import allowed_type_pairs, load_config, load_splits  # noqa: E402
from biored.models.qlora import (  # noqa: E402
    load_model,
    load_tokenizer,
    lora_config,
    parse_generation,
    prompt_text,
    sft_config,
    stop_token_ids,
    to_example,
    upcast_trainable,
)
from biored.track import log_run  # noqa: E402

model_id = args.model
cand = next((c for c in smoke["candidates"] if c["id"] == model_id), {"id": model_id})
kwargs = cand.get("chat_template_kwargs", cfg.get("chat_template_kwargs") or {})
trust = args.trust_remote_code or cand.get("trust_remote_code", False)
set_seed(13)

paths = load_config(args.data_config, args.root)
splits = load_splits({s: paths[s] for s in ("train", "dev")})        # test is never loaded
train, dev = splits["train"], splits["dev"]
eligible = {t for pair in allowed_type_pairs(train) for t in pair}
system = Path(cfg["system_prompt"]).read_text(encoding="utf-8")
gen_docs = sorted(dev, key=lambda d: d.pmid)[:2]

metrics = {"load_ok": 0.0, "train_ok": 0.0, "gen_ok": 0.0, "passed": 0.0}
params = {"model": model_id, "chat_template_kwargs": kwargs, "steps": smoke["steps"], "split": "train+dev"}
gpu = torch.cuda.is_available()
if gpu:
    torch.cuda.reset_peak_memory_stats()

try:  # 1. load in 4-bit, and check the chat template puts the JSON right after the prompt
    t0 = time.time()
    tok = load_tokenizer(model_id, trust)
    # the longest train example (does it fit in T4 memory?) + 19 random ones, the same for every model
    every = [to_example(d, eligible, system, tok, kwargs) for d in train]
    top = max(range(len(every)), key=lambda i: len(every[i]["input_ids"]))
    rest = random.Random(0).sample([i for i in range(len(every)) if i != top], smoke["steps"] - 1)
    examples = [every[top]] + [every[i] for i in rest]
    params["longest_example_tokens"] = len(every[top]["input_ids"])
    model = load_model(model_id, quantize=True, trust_remote_code=trust)
    params["model_class"] = type(model).__name__
    metrics.update(load_ok=1.0, load_s=time.time() - t0)
    print(f"loaded {model_id} as {type(model).__name__} in {time.time() - t0:.0f}s")
except Exception as e:  # noqa: BLE001
    traceback.print_exc()
    params["error"] = f"load: {type(e).__name__}: {e}"[:300]

if metrics["load_ok"]:
    try:  # 2. twenty optimizer steps, one abstract each
        ds = Dataset.from_list([{"input_ids": e["input_ids"], "labels": e["labels"]} for e in examples])
        sargs = sft_config({**cfg, "max_length": max(len(e["input_ids"]) for e in examples), "warmup": 0},
                           "/tmp/qlora_smoke", 13, max_steps=smoke["steps"], gradient_accumulation_steps=1,
                           logging_steps=1, save_strategy="no")
        trainer = SFTTrainer(model=model, args=sargs, train_dataset=ds, peft_config=lora_config(cfg),
                             processing_class=tok)
        params["trainable_params"] = upcast_trainable(trainer.model)
        t0 = time.time()
        trainer.train()
        losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
        finite = all(math.isfinite(x) for x in losses)
        # A pretrained model starts far below random guessing (ln vocab); near it, the weights did not load
        loaded = losses[0] < 0.5 * math.log(len(tok))
        if not loaded:
            params["error"] = f"train: first loss {losses[0]:.2f} is near random guessing; weights not loaded?"
        metrics.update(s_per_step=(time.time() - t0) / smoke["steps"], first_loss=losses[0],
                       last_loss=losses[-1], train_ok=float(finite and loaded))
        print(f"train: {metrics['s_per_step']:.2f} s/step, loss {losses[0]:.3f} -> {losses[-1]:.3f}")
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        params["error"] = f"train: {type(e).__name__}: {e}"[:300]

if metrics["train_ok"]:
    try:  # 3. generate one answer per dev abstract (4-bit model + adapter, greedy)
        model = trainer.model
        model.eval()
        model.config.use_cache = True
        tok.padding_side = "left"
        stops = stop_token_ids(tok, examples[0]["end_text"])
        times, parsed = [], []
        for d in gen_docs:
            enc = tok(prompt_text(tok, d, eligible, system, kwargs), add_special_tokens=False,
                      return_tensors="pt").to(model.device)
            if gpu:
                torch.cuda.synchronize()
            t0 = time.time()
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=512, do_sample=False, eos_token_id=stops,
                                     pad_token_id=tok.pad_token_id)
            if gpu:
                torch.cuda.synchronize()
            times.append(time.time() - t0)
            text = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            rels, info = parse_generation(text, d, eligible)
            parsed.append(not info["failed"])
            print(f"generated {len(out[0]) - enc['input_ids'].shape[1]} tokens in {times[-1]:.1f}s, "
                  f"parsed={not info['failed']}, kept={len(rels)}: {text[:160]!r}")
        metrics.update(gen_s_per_abstract=float(np.mean(times)), parsed_share=float(np.mean(parsed)),
                       gen_ok=float(len(times) == len(gen_docs)))
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        params["error"] = f"generate: {type(e).__name__}: {e}"[:300]

if gpu:
    metrics["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
metrics["passed"] = float(metrics["load_ok"] and metrics["train_ok"] and metrics["gen_ok"])
log_run(f"qlora_smoke_{slug(model_id)}", params, metrics)
print(json.dumps({"params": params, "metrics": metrics}, indent=1, default=str))