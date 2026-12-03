"""Phase 7: token lengths of the QLoRA examples, and the training-vs-inference text check.

Runs in the Codespace (needs transformers, no GPU or torch): the tokenizer is all it downloads.
Loads train and dev only. Prints prompt / answer / total token lengths, the max_length and
max_new_tokens to put in configs/qlora.yaml, and one decoded training example next to the
inference prompt for the same document. Exit code 1 if a train example exceeds max_length or
the two texts differ.

Usage: python scripts/qlora_lengths.py [--config configs/qlora.yaml] [--model ID] [--root DIR]
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import yaml

from biored.data import allowed_type_pairs, load_config, load_splits
from biored.models.qlora import boundary_report, load_tokenizer, prompt_text, to_example

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/qlora.yaml")
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
ap.add_argument("--model", default=None, help="overrides the config (check each smoke-test candidate)")
args = ap.parse_args()

cfg = yaml.safe_load(open(args.config))
model_id = args.model or cfg["model"]
kwargs = cfg.get("chat_template_kwargs") or {}
for c in cfg.get("smoke", {}).get("candidates", []):
    if args.model and c["id"] == args.model:
        kwargs = c.get("chat_template_kwargs", kwargs)

paths = load_config(args.data_config, args.root)
splits = load_splits({s: paths[s] for s in ("train", "dev")})        # test is never loaded
train, dev = splits["train"], splits["dev"]
eligible = {t for pair in allowed_type_pairs(train) for t in pair}
system = Path(cfg["system_prompt"]).read_text(encoding="utf-8")
tok = load_tokenizer(model_id, cfg.get("trust_remote_code", False))

fail = []
print(f"model {model_id}, template kwargs {kwargs}, system prompt {cfg['system_prompt']}")
longest = 0
for name, docs in (("train", train), ("dev", dev)):
    ex = [to_example(d, eligible, system, tok, kwargs) for d in docs]
    p = np.array([e["n_prompt"] for e in ex])
    c = np.array([e["n_completion"] for e in ex])
    t = p + c
    longest = max(longest, int(c.max()))
    for label, a in (("prompt", p), ("answer", c), ("total", t)):
        q = np.percentile(a, [50, 90, 99]).round().astype(int).tolist()
        print(f"{name:5s} {label:6s} median={q[0]} p90={q[1]} p99={q[2]} max={a.max()}")
    if name == "train":
        over = int((t > cfg["max_length"]).sum())
        print(f"train examples over max_length={cfg['max_length']}: {over}")
        if over:
            fail.append(f"{over} train examples exceed max_length")
        train_max = int(t.max())

suggest_len = 256 * math.ceil(train_max / 256)
suggest_new = max(1024, 256 * math.ceil(1.5 * longest / 256))
print(f"\nsuggested max_length: {suggest_len}  (longest train example {train_max} tokens, rounded up to 256)")
print(f"suggested max_new_tokens: {suggest_new}  (longest train/dev gold answer {longest} tokens x 1.5)")

# Training vs inference text, on the first train document
d = train[0]
rep = boundary_report(tok, to_example(d, eligible, system, tok, kwargs),
                      prompt_text(tok, d, eligible, system, kwargs))
print(f"\nPMID {d.pmid}: training prompt == inference prompt: {rep['match']}")
print(f"  training prompt ends  {rep['train_tail']!r}")
print(f"  inference prompt ends {rep['inference_tail']!r}")
print(f"  answer starts         {rep['answer_starts']!r}")
if not rep["match"]:
    fail.append("training and inference prompts differ")

print("\n" + ("OK" if not fail else "FAILED: " + "; ".join(fail)))
sys.exit(1 if fail else 0)
