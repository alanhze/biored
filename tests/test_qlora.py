"""Phase 7 tests that need no GPU, torch or model download: the QLoRA training target and the
parser shared with Claude. Made-up text, safe to commit."""
import json
from types import SimpleNamespace

import pytest

from biored.data import load_pubtator
from biored.eval import pair_key
from biored.frontier.prompt import parse, parse_text
from biored.models.qlora import CHAT_KWARGS, answer_text, target_relations, to_example

FIXTURE = "\n".join([
    "111|t|Aspirin and BRCA1 in cancer.",
    "111|a|Cancer risk fell. BRCA1 was mutated.",
    "111\t0\t7\tAspirin\tChemicalEntity\tD001241",
    "111\t12\t17\tBRCA1\tGeneOrGeneProduct\t672",
    "111\t21\t27\tcancer\tDiseaseOrPhenotypicFeature\tD009369",
    "111\t29\t35\tCancer\tDiseaseOrPhenotypicFeature\tD009369",
    "111\t47\t52\tBRCA1\tGeneOrGeneProduct\t672",
    "111\tNegative_Correlation\tD001241\tD009369\tNo",
    "111\tAssociation\t672\tD009369\tNovel",
    "111\tBind\t672\t672\tNovel",                  # self-relation, as in 4 train abstracts
]) + "\n"
ELIGIBLE = {"ChemicalEntity", "GeneOrGeneProduct", "DiseaseOrPhenotypicFeature", "SequenceVariant"}


@pytest.fixture
def doc(tmp_path):
    p = tmp_path / "toy.pubtator"
    p.write_text(FIXTURE, encoding="utf-8")
    return load_pubtator(p)[0]


def as_set(rels):
    return {(pair_key(r), r.type, r.novel) for r in rels}


def test_answer_has_fixed_order_and_no_self_relations(doc):
    rels = target_relations(doc, ELIGIBLE)
    assert [r.type for r in rels] == ["Association", "Negative_Correlation"]
    assert all(r.e1 != r.e2 for r in rels)


def test_answer_parses_back_to_every_target(doc):
    """The model is never trained on a relation that parse_text would drop."""
    rels, info = parse_text(answer_text(doc, ELIGIBLE), doc, ELIGIBLE)
    assert info == {"failed": False, "dropped": 0, "kept": 2}
    assert as_set(rels) == as_set(target_relations(doc, ELIGIBLE))


def test_example_format(doc):
    ex = to_example(doc, ELIGIBLE, "SYSTEM")
    assert [m["role"] for m in ex["prompt"]] == ["system", "user"]
    assert "<answer>" not in ex["prompt"][1]["content"]               # no answer, no few-shot examples
    assert ex["completion"] == [{"role": "assistant", "content": answer_text(doc, ELIGIBLE)}]
    assert ex["chat_template_kwargs"] == CHAT_KWARGS == {"enable_thinking": False}
    assert [m["role"] for m in to_example(doc, ELIGIBLE, "")["prompt"]] == ["user"]


@pytest.mark.parametrize("text", [
    None, "", '{"relations": [{"entity1_id": "672"', "[]", '{"other": []}', '{"relations": {"a": 1}}',
    '{"relations": []} trailing text',
])
def test_unusable_output_is_a_failed_document(doc, text):
    assert parse_text(text, doc, ELIGIBLE) == ([], {"failed": True, "dropped": 0})


def test_unusable_items_are_dropped(doc):
    good = {"entity1_id": "D009369", "entity2_id": "672", "type": "association", "novel": "NOVEL"}
    items = [good,
             {**good, "entity1_id": "672", "entity2_id": "D009369"},          # same pair again
             {**good, "entity1_id": 672},                                    # not a string
             {k: v for k, v in good.items() if k != "novel"},                # missing key
             "not an object",
             {**good, "entity1_id": "D001241", "entity2_id": "C999"},        # unknown ID
             {**good, "entity2_id": "D009369"},                              # self-pair
             {**good, "entity1_id": "D001241", "type": "Inhibits"}]          # unknown type
    rels, info = parse_text(json.dumps({"relations": items}), doc, ELIGIBLE)
    assert [(r.e1, r.e2, r.type, r.novel) for r in rels] == [("D009369", "672", "Association", "Novel")]
    assert info == {"failed": False, "dropped": 7, "kept": 1}


def test_parse_wrapper_keeps_the_phase5_record(doc):
    usage = SimpleNamespace(model_dump=lambda: {"input_tokens": 10, "output_tokens": 5})
    msg = SimpleNamespace(stop_reason="end_turn", usage=usage,
                          content=[SimpleNamespace(type="thinking"),
                                   SimpleNamespace(type="text", text=answer_text(doc, ELIGIBLE))])
    _, info = parse(msg, doc, ELIGIBLE)
    assert info == {"stop_reason": "end_turn", "usage": {"input_tokens": 10, "output_tokens": 5},
                    "failed": False, "dropped": 0, "kept": 2}
    refused = SimpleNamespace(stop_reason="refusal", usage=usage, content=[])
    assert parse(refused, doc, ELIGIBLE)[1]["failed"] is True