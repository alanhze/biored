"""Phase 7: QLoRA decoder ablation. Prompt/answer formatting and generation, shared by
scripts/train_qlora.py (dev) and the Phase 8 test run.

Walkthrough code with these changes for this repo:
- the answer leaves out the relations parse_text() would drop (on train: the 4 self-relations),
  the same rule render_doc() applies to Claude's worked examples;
- every example carries chat_template_kwargs={"enable_thinking": False}, so TRL renders the
  training prompt exactly like the inference prompt (TRL >= 0.20 reads this column);
- answers are parsed with parse_text(), the rules used for Claude's output.
torch is imported inside generate(), so this module imports without it (CI, tests).
"""
from __future__ import annotations

import json
import time

from biored.frontier.prompt import parse_text, render_doc

CHAT_KWARGS = {"enable_thinking": False}


def target_relations(doc, eligible: set[str]) -> list:
    """Gold relations the model is trained to write, in a fixed order (type, then pair)."""
    def usable(eid):
        return eid in doc.entities and doc.entities[eid].type in eligible
    rels = [r for r in doc.relations if r.e1 != r.e2 and usable(r.e1) and usable(r.e2)]
    return sorted(rels, key=lambda r: (r.type, r.key))


def answer_text(doc, eligible: set[str]) -> str:
    return json.dumps({"relations": [{"entity1_id": r.e1, "entity2_id": r.e2,
                                      "type": r.type, "novel": r.novel}
                                     for r in target_relations(doc, eligible)]})


def prompt_messages(doc, eligible: set[str], system: str) -> list[dict]:
    """No few-shot examples: the fine-tune learns the format. An empty system means none."""
    msgs = [{"role": "system", "content": system}] if system else []
    return msgs + [{"role": "user", "content": render_doc(doc, eligible)}]


def to_example(doc, eligible: set[str], system: str) -> dict:
    return {"prompt": prompt_messages(doc, eligible, system),
            "completion": [{"role": "assistant", "content": answer_text(doc, eligible)}],
            "chat_template_kwargs": CHAT_KWARGS}


def inference_text(tok, doc, eligible: set[str], system: str) -> str:
    return tok.apply_chat_template(prompt_messages(doc, eligible, system), add_generation_prompt=True,
                                   tokenize=False, **CHAT_KWARGS)


def token_lengths(tok, docs, eligible: set[str], system: str) -> list[tuple[int, int]]:
    """(prompt + answer tokens, answer tokens) per document, through the chat template."""
    out = []
    for d in docs:
        ex = to_example(d, eligible, system)
        full = tok.apply_chat_template(ex["prompt"] + ex["completion"], tokenize=False, **CHAT_KWARGS)
        out.append((len(tok(full, add_special_tokens=False)["input_ids"]),
                    len(tok(answer_text(d, eligible), add_special_tokens=False)["input_ids"])))
    return out


def generate(model, tok, docs, eligible: set[str], system: str, max_new_tokens: int,
             batch_size: int = 8) -> tuple[dict, dict]:
    """Greedy answers, parsed with Claude's rules. Returns ({pmid: [Relation]}, stats).

    stats["gpu_s_per_abstract"] is wall time inside generate() divided by the number of
    abstracts, on one GPU with batches of `batch_size` (report the batch size with it)."""
    import torch

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    tok.padding_side = "left"
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id}
    texts = {d.pmid: inference_text(tok, d, eligible, system) for d in docs}
    order = sorted(docs, key=lambda d: len(texts[d.pmid]))            # similar lengths, less padding
    pred, n = {}, {"failed": 0, "dropped": 0, "kept": 0, "hit_max": 0}
    seconds = 0.0
    model.eval()
    for i in range(0, len(order), batch_size):
        chunk = order[i:i + batch_size]
        enc = tok([texts[d.pmid] for d in chunk], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(model.device)
        sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 use_cache=True, pad_token_id=tok.pad_token_id)
        sync()
        seconds += time.perf_counter() - t0
        for d, ids in zip(chunk, out[:, enc["input_ids"].shape[1]:].tolist()):
            n["hit_max"] += not (set(ids) & eos)                     # cut off: JSON is incomplete
            text = tok.decode(ids, skip_special_tokens=True).split("</think>")[-1].strip()
            rels, info = parse_text(text, d, eligible)
            pred[d.pmid] = rels
            n["failed"] += info["failed"]
            n["dropped"] += info["dropped"]
            n["kept"] += len(rels)
    stats = {**n, "n_docs": len(docs), "gpu_seconds": seconds,
             "gpu_s_per_abstract": seconds / max(len(docs), 1),
             "batch_size": batch_size, "max_new_tokens": max_new_tokens}
    return pred, stats