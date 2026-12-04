"""Phase 7 tests: answer construction, prompt/label masking, the train-vs-inference check, and the
parse_text refactor. A tiny stand-in tokenizer with a Qwen3-style chat template replaces a real one,
so nothing is downloaded and torch is not needed. Made-up text, safe to commit."""
import json
import re
from types import SimpleNamespace

import pytest

from biored.data import load_pubtator
from biored.eval import validate_preds
from biored.frontier.prompt import parse, parse_text
from biored.models.qlora import (
    ANSWER_ORDERS,
    answer_json,
    answer_relations,
    boundary_report,
    clean_generation,
    parse_generation,
    prompt_text,
    stop_token_ids,
    to_example,
)

FIXTURE = "\n".join([
    "111|t|Aspirin and BRCA1 in cancer.",
    "111|a|Cancer risk fell. BRCA1 was mutated in mice.",
    "111\t0\t7\tAspirin\tChemicalEntity\tD001241",
    "111\t12\t17\tBRCA1\tGeneOrGeneProduct\t672",
    "111\t21\t27\tcancer\tDiseaseOrPhenotypicFeature\tD009369",
    "111\t29\t35\tCancer\tDiseaseOrPhenotypicFeature\tD009369",
    "111\t47\t52\tBRCA1\tGeneOrGeneProduct\t672",
    "111\t67\t71\tmice\tOrganismTaxon\t10090",
    "111\tNegative_Correlation\tD001241\tD009369\tNo",
    "111\tAssociation\t672\tD009369\tNovel",
    "111\tBind\t672\t672\tNovel",                  # self-relation: never a target
    "111\tAssociation\t672\t10090\tNo",            # organism: not an eligible entity type
]) + "\n"
ELIGIBLE = {"ChemicalEntity", "DiseaseOrPhenotypicFeature", "GeneOrGeneProduct", "SequenceVariant"}
SYSTEM = "Extract relations."
THINK_OFF = {"enable_thinking": False}


class StubTokenizer:
    """Character-level tokenizer; ChatML special tokens are single ids. Its chat template behaves like
    Qwen3's: the last assistant turn gets an (empty) think block, and the generation prompt gets one
    only when enable_thinking=False. honor_thinking=False imitates a template without that switch."""
    SPECIAL = ["<|im_start|>", "<|im_end|>"]
    eos_token, pad_token = "<|im_end|>", "<|im_end|>"

    def __init__(self, honor_thinking=True):
        self.honor_thinking = honor_thinking
        self.eos_token_id = self.pad_token_id = 1_000_001

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False, enable_thinking=True):
        s = ""
        for i, m in enumerate(msgs):
            body = m["content"]
            if m["role"] == "assistant" and i == len(msgs) - 1:
                body = "<think>\n\n</think>\n\n" + body
            s += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
        if add_generation_prompt:
            s += "<|im_start|>assistant\n"
            if self.honor_thinking and enable_thinking is False:
                s += "<think>\n\n</think>\n\n"
        return s

    def __call__(self, text, add_special_tokens=False):
        ids = []
        for part in re.split(r"(<\|im_start\|>|<\|im_end\|>)", text):
            if part in self.SPECIAL:
                ids.append(1_000_000 + self.SPECIAL.index(part))
            else:
                ids.extend(ord(c) for c in part)
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(("" if skip_special_tokens else self.SPECIAL[i - 1_000_000]) if i >= 1_000_000 else chr(i)
                       for i in ids)


@pytest.fixture
def doc(tmp_path):
    p = tmp_path / "toy.pubtator"
    p.write_text(FIXTURE, encoding="utf-8")
    return load_pubtator(p)[0]


def as_set(rels):
    return {(tuple(sorted((r.e1, r.e2))), r.type, r.novel) for r in rels}


def test_answer_is_sorted_and_skips_unreachable(doc):
    rels = answer_relations(doc, ELIGIBLE)
    assert [(r.type, r.key) for r in rels] == [("Association", ("672", "D009369")),
                                                ("Negative_Correlation", ("D001241", "D009369"))]
    assert json.loads(answer_json(doc, ELIGIBLE))["relations"][0] == {
        "entity1_id": "672", "entity2_id": "D009369", "type": "Association", "novel": "Novel"}


def test_answer_round_trips_through_parse_text(doc):
    rels, info = parse_text(answer_json(doc, ELIGIBLE), doc, ELIGIBLE)
    assert info == {"failed": False, "dropped": 0, "kept": 2}
    assert as_set(rels) == as_set(answer_relations(doc, ELIGIBLE))
    validate_preds({doc.pmid: rels}, [doc])


def test_example_masks_the_prompt(doc):
    tok = StubTokenizer()
    ex = to_example(doc, ELIGIBLE, SYSTEM, tok, THINK_OFF)
    n = ex["n_prompt"]
    assert ex["labels"][:n] == [-100] * n
    assert ex["labels"][n:] == ex["input_ids"][n:]
    target = tok.decode(ex["input_ids"][n:])
    assert target == answer_json(doc, ELIGIBLE) + "<|im_end|>\n"
    assert ex["end_text"] == "<|im_end|>\n"
    assert stop_token_ids(tok, ex["end_text"]) == [1_000_001]


def test_training_prompt_equals_inference_prompt(doc):
    tok = StubTokenizer()
    ex = to_example(doc, ELIGIBLE, SYSTEM, tok, THINK_OFF)
    rep = boundary_report(tok, ex, prompt_text(tok, doc, ELIGIBLE, SYSTEM, THINK_OFF))
    assert rep["match"]
    assert rep["train_tail"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert rep["answer_starts"].startswith('{"relations"')


def test_thinking_left_on_is_caught(doc):
    with pytest.raises(ValueError, match="enable_thinking"):
        to_example(doc, ELIGIBLE, SYSTEM, StubTokenizer(), {})          # think block would land in the answer
    with pytest.raises(ValueError, match="enable_thinking"):
        to_example(doc, ELIGIBLE, SYSTEM, StubTokenizer(honor_thinking=False), THINK_OFF)


def test_generation_cleanup(doc):
    gen = "<think>\n\n</think>\n\n" + answer_json(doc, ELIGIBLE) + "\n"
    assert clean_generation(gen) == answer_json(doc, ELIGIBLE)
    rels, info = parse_generation(gen, doc, ELIGIBLE)
    assert not info["failed"] and len(rels) == 2


def test_parse_text_failures_and_drops(doc):
    full = answer_json(doc, ELIGIBLE)
    assert parse_text(full[:-5], doc, ELIGIBLE)[1]["failed"]                      # cut off at max_new_tokens
    assert parse_text(None, doc, ELIGIBLE)[1]["failed"]                           # no text block
    assert parse_text('{"relations": "none"}', doc, ELIGIBLE)[1]["failed"]       # not a list
    assert parse_text('[]', doc, ELIGIBLE)[1]["failed"]
    items = [{"entity1_id": "672", "entity2_id": "D009369", "type": "association", "novel": "novel"},
             {"entity1_id": "D009369", "entity2_id": "672", "type": "Bind", "novel": "No"},        # duplicate pair
             {"entity1_id": "672", "entity2_id": "10090", "type": "Association", "novel": "No"},   # ineligible
             {"entity1_id": "X1", "entity2_id": "672", "type": "Association", "novel": "No"},      # unknown ID
             {"entity1_id": "672", "type": "Association", "novel": "No"},                          # missing key
             {"entity1_id": 672, "entity2_id": "D001241", "type": "Association", "novel": "No"},   # not a string
             "garbage"]
    rels, info = parse_text(json.dumps({"relations": items}), doc, ELIGIBLE)
    assert info == {"failed": False, "dropped": 6, "kept": 1}
    assert as_set(rels) == {(("672", "D009369"), "Association", "Novel")}         # labels canonicalised


def test_parse_wrapper_keeps_its_output(doc):
    """parse(message) must return what it returned before the refactor: same keys, same values."""
    usage = SimpleNamespace(model_dump=lambda: {"input_tokens": 10, "output_tokens": 5})
    blocks = [SimpleNamespace(type="thinking", text=None),
              SimpleNamespace(type="text", text=answer_json(doc, ELIGIBLE))]
    msg = SimpleNamespace(stop_reason="end_turn", usage=usage, content=blocks)
    rels, info = parse(msg, doc, ELIGIBLE)
    assert len(rels) == 2
    assert info == {"stop_reason": "end_turn", "usage": {"input_tokens": 10, "output_tokens": 5},
                    "failed": False, "dropped": 0, "kept": 2}
    refused = SimpleNamespace(stop_reason="refusal", usage=usage, content=[])
    assert parse(refused, doc, ELIGIBLE) == ([], {"stop_reason": "refusal", "usage": usage.model_dump(),
                                                   "failed": True, "dropped": 0})


def test_text_order(doc):
    # Aspirin (D001241) starts at 0, BRCA1 (672) at 12, cancer (D009369) at 21
    by_type = answer_relations(doc, ELIGIBLE)
    by_text = answer_relations(doc, ELIGIBLE, order="text")
    assert [r.key for r in by_type] == [("672", "D009369"), ("D001241", "D009369")]
    assert [r.key for r in by_text] == [("D001241", "D009369"), ("672", "D009369")]
    assert as_set(by_text) == as_set(by_type)                      # same relations, other order
    assert json.loads(answer_json(doc, ELIGIBLE, "text"))["relations"][0]["entity1_id"] == "D001241"
    with pytest.raises(ValueError, match="answer order"):
        answer_relations(doc, ELIGIBLE, order="random")
    assert ANSWER_ORDERS == ("type", "text")


def test_text_order_example_and_parse(doc):
    tok = StubTokenizer()
    ex = to_example(doc, ELIGIBLE, SYSTEM, tok, THINK_OFF, order="text")
    assert tok.decode(ex["input_ids"][ex["n_prompt"]:]) == answer_json(doc, ELIGIBLE, "text") + "<|im_end|>\n"
    assert ex["input_ids"][:ex["n_prompt"]] == to_example(doc, ELIGIBLE, SYSTEM, tok, THINK_OFF)["input_ids"][:ex["n_prompt"]]
    _, info = parse_text(answer_json(doc, ELIGIBLE, "text"), doc, ELIGIBLE)
    assert info == {"failed": False, "dropped": 0, "kept": 2}
