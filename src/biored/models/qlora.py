"""Phase 7: QLoRA decoder ablation. A 1-2B open decoder learns to write the same JSON answer Claude writes.

This module builds the training examples and parses generations. It imports no torch at module level,
so its tests and scripts/qlora_lengths.py run in the Codespace; the loaders import torch when called.

Training and inference see the same prompt text because both come from prompt_text(). to_example()
also checks that the chat template puts nothing between that prompt and the JSON answer (for Qwen3
that means the empty <think></think> block must already be in the prompt, i.e. enable_thinking=False).
Examples are pre-tokenized with explicit labels (-100 on the prompt), so the loss is on the answer and
its end-of-turn token only, whatever TRL version Kaggle installs.
"""
from __future__ import annotations

import json

from biored.frontier.prompt import parse_text, render_doc

INSTRUCTION = "Extract every relation for this abstract.\n\n"


ANSWER_ORDERS = ("type", "text")


def answer_relations(doc, eligible: set[str], order: str = "type") -> list:
    """Gold relations a pair-based model can express (two different listed, eligible entities).

    order="type": by type, then by ID pair, the order the Claude worked examples use (round 1).
    order="text": by where the pair first appears in the abstract: the earlier of the two
    entities' first mentions, then the later one, then the ID pair. Every relation's type is
    then its own decision instead of following from its block in the list.

    Round 2 (EVAL.md) compared the two at the same budget (6 epochs, 378 optimizer steps). At
    epoch 3, text order scored 0.432 dev pair+type F1 against 0.319 for type order, with similar
    pair F1 (results/runs/qlora_dev_r2b_s13.json, qlora_dev_r2a_s13.json).
    """
    rels = [r for r in doc.relations
            if r.e1 != r.e2 and all(x in doc.entities and doc.entities[x].type in eligible for x in (r.e1, r.e2))]
    if order == "type":
        return sorted(rels, key=lambda r: (r.type, r.key))
    if order == "text":
        first = {i: min(m.start for m in e.mentions) for i, e in doc.entities.items() if e.mentions}
        return sorted(rels, key=lambda r: (*sorted((first[r.e1], first[r.e2])), r.key))
    raise ValueError(f"answer order {order!r}; use one of {ANSWER_ORDERS}")


def answer_json(doc, eligible: set[str], order: str = "type") -> str:
    """The target text. Same JSON layout as render_doc(..., with_answer=True)."""
    return json.dumps({"relations": [{"entity1_id": r.e1, "entity2_id": r.e2, "type": r.type, "novel": r.novel}
                                     for r in answer_relations(doc, eligible, order)]})


def messages(doc, eligible: set[str], system: str) -> list[dict]:
    return [{"role": "system", "content": system},
            {"role": "user", "content": INSTRUCTION + render_doc(doc, eligible)}]


def prompt_text(tok, doc, eligible: set[str], system: str, template_kwargs: dict) -> str:
    """The exact text the model sees before its answer, in training and at inference."""
    return tok.apply_chat_template(messages(doc, eligible, system), tokenize=False,
                                   add_generation_prompt=True, **template_kwargs)


def to_example(doc, eligible: set[str], system: str, tok, template_kwargs: dict, order: str = "type") -> dict:
    """Pre-tokenized training example: input_ids, labels (-100 on the prompt) and lengths."""
    answer = answer_json(doc, eligible, order)
    prompt = prompt_text(tok, doc, eligible, system, template_kwargs)
    full = tok.apply_chat_template(messages(doc, eligible, system) + [{"role": "assistant", "content": answer}],
                                   tokenize=False, **template_kwargs)
    if not full.startswith(prompt):
        raise ValueError("chat template renders the prompt differently with and without the answer; "
                         f"prompt ends {prompt[-80:]!r}, full text has {full[len(prompt) - 80:len(prompt)]!r}")
    completion = full[len(prompt):]
    if not completion.startswith(answer):
        raise ValueError(f"chat template inserts {completion[:completion.find('{')][:80]!r} before the JSON "
                         "answer. For Qwen3/Qwen3.5 set chat_template_kwargs: {enable_thinking: false}.")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(completion, add_special_tokens=False)["input_ids"]
    return {"pmid": doc.pmid, "input_ids": p_ids + c_ids, "labels": [-100] * len(p_ids) + c_ids,
            "n_prompt": len(p_ids), "n_completion": len(c_ids), "end_text": completion[len(answer):]}


def boundary_report(tok, example: dict, inference_prompt: str) -> dict:
    """Decode a training example's prompt part and an inference prompt for the same document,
    and compare them. The Done-when check: they must be identical, including any thinking tags."""
    train_prompt = tok.decode(example["input_ids"][:example["n_prompt"]], skip_special_tokens=False)
    infer_prompt = tok.decode(tok(inference_prompt, add_special_tokens=False)["input_ids"],
                              skip_special_tokens=False)
    answer_start = tok.decode(example["input_ids"][example["n_prompt"]:][:12], skip_special_tokens=False)
    return {"match": train_prompt == infer_prompt, "train_tail": train_prompt[-60:],
            "inference_tail": infer_prompt[-60:], "answer_starts": answer_start}


def stop_token_ids(tok, end_text: str, extra=None) -> list[int]:
    """End-of-turn token taken from the template's own suffix (e.g. <|im_end|>), plus eos."""
    ids = list(extra or [])
    first = tok(end_text, add_special_tokens=False)["input_ids"][:1]
    for i in first + ([tok.eos_token_id] if tok.eos_token_id is not None else []):
        if i not in ids:
            ids.append(i)
    return ids


def clean_generation(text: str) -> str:
    """Drop a thinking block if the model wrote one, and surrounding whitespace."""
    return text.rsplit("</think>", 1)[-1].strip()


def parse_generation(text: str, doc, eligible: set[str]) -> tuple[list, dict]:
    """Same parsing rules as Claude's answers (biored.frontier.prompt.parse_text)."""
    return parse_text(clean_generation(text), doc, eligible)


# ---------------------------------------------------------------------------------------------
# GPU-side helpers (import torch / transformers / peft / trl only when called)

def load_tokenizer(model_id: str, trust_remote_code: bool = False):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(model_id: str, quantize: bool, trust_remote_code: bool = False):
    """quantize=True: 4-bit NF4 base for QLoRA training. False: float16, for merged inference.
    T4 has no bfloat16, so everything that is not 4-bit is float16. Without CUDA (code checks
    only) it loads float32 on CPU."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    if not torch.cuda.is_available():
        return AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32,
                                                    trust_remote_code=trust_remote_code)
    kw = {"dtype": torch.float16, "device_map": {"": 0}, "trust_remote_code": trust_remote_code}
    if quantize:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    return AutoModelForCausalLM.from_pretrained(model_id, **kw)


def lora_config(cfg: dict):
    from peft import LoraConfig
    return LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                      target_modules="all-linear", task_type="CAUSAL_LM")


def sft_config(cfg: dict, output_dir: str, seed: int, **override):
    """SFTConfig with the walkthrough's settings. TRL renames arguments between versions, so
    unknown names fail here with a clear message instead of deep inside the trainer."""
    import dataclasses

    import torch
    import trl
    from trl import SFTConfig
    names = {f.name for f in dataclasses.fields(SFTConfig)}
    gpu = torch.cuda.is_available()
    kw = dict(output_dir=output_dir, num_train_epochs=cfg["epochs"],
              per_device_train_batch_size=cfg["batch_size"], gradient_accumulation_steps=cfg["grad_accum"],
              learning_rate=cfg["lr"], lr_scheduler_type=cfg["scheduler"],
              fp16=gpu, bf16=False, use_cpu=not gpu,                 # T4: float16, no bfloat16
              gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
              max_length=cfg["max_length"], logging_steps=cfg.get("logging_steps", 5),
              save_strategy="epoch", report_to="none", seed=seed, data_seed=seed)
    # transformers 5 dropped warmup_ratio; a float warmup_steps < 1 is now the ratio
    kw["warmup_ratio" if "warmup_ratio" in names else "warmup_steps"] = cfg["warmup"]
    kw.update(override)
    unknown = sorted(set(kw) - names)
    if unknown:
        raise TypeError(f"SFTConfig in TRL {trl.__version__} has no {unknown}; check its docs and rename")
    return SFTConfig(**kw)


def upcast_trainable(model) -> int:
    """Recent TRL stores the LoRA weights of a 4-bit model in bfloat16. The T4 trains in float16
    with a gradient scaler, which wants float32 master weights, so cast them back. Call after
    SFTTrainer(...) and before trainer.train(). Returns the number of trainable parameters."""
    import torch
    n = 0
    for p in model.parameters():
        if p.requires_grad:
            if p.dtype != torch.float32:
                p.data = p.data.float()
            n += p.numel()
    return n
