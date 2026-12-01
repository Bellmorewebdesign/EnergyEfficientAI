"""MedQuAD preparation: parsing, cleaning, leakage control, budget formatting. No torch needed."""

import json
import math

from medipredict.evaluation import rouge_l_f1, score_item
from medipredict.finetune import data as D
from medipredict.prompting import budget_words, build_messages, format_target
from tiny_assets import write_fake_medquad

TIERS = {"low": 64, "medium": 160, "high": 288}


def test_xml_parse_and_empty_answers_dropped(tmp_path):
    rows = D.load_medquad_xml(write_fake_medquad(tmp_path / "mq"))
    assert len(rows) == 6 * 3 * 4 + 1
    assert {"doc_id", "question", "answer", "qtype", "source"} <= set(rows[0])
    kept, stats = D.clean_and_filter(rows, 3, 5)
    assert stats["dropped_empty_answer"] == 1 and len(kept) == 72
    assert all(not r["question"].endswith(" ?") for r in kept)


def test_duplicates_removed():
    r = {"doc_id": "a", "source": "", "qtype": "", "question": "What is gout ?", "answer": "Gout is a form of arthritis caused by uric acid."}
    kept, stats = D.clean_and_filter([r, dict(r, doc_id="b")], 3, 5)
    assert len(kept) == 1 and stats["dropped_duplicate"] == 1


def test_table_loader_autodetects_columns(tmp_path):
    p = tmp_path / "mq.jsonl"
    p.write_text(json.dumps({"Question": "What is gout?", "Answer": "A form of arthritis.", "qtype": "information"}) + "\n")
    rows = D.load_medquad_table(p)
    assert rows[0]["question"] == "What is gout?" and rows[0]["qtype"] == "information"


def test_eval_overlap_filter():
    rows = [{"question": "What are the warning signs of a stroke?"}, {"question": "What causes gout?"}]
    kept, dropped = D.drop_eval_overlap(rows, ["What are the warning signs of a stroke?"], 0.6)
    assert dropped == 1 and kept[0]["question"] == "What causes gout?"


def test_split_is_deterministic_and_grouped_by_document(tmp_path):
    rows, _ = D.clean_and_filter(D.load_medquad_xml(write_fake_medquad(tmp_path / "mq")), 3, 5)
    s1 = D.split_by_document(rows, 0.2, 0.2, seed=7)
    s2 = D.split_by_document(list(reversed(rows)), 0.2, 0.2, seed=7)
    for k in s1:
        assert sorted(r["question"] for r in s1[k]) == sorted(r["question"] for r in s2[k])
    docs = {k: {r["doc_id"] for r in v} for k, v in s1.items()}
    assert not (docs["train"] & docs["val"]) and not (docs["train"] & docs["test"]) and not (docs["val"] & docs["test"])


def test_trim_prefers_sentence_boundaries():
    text = "One two three. Four five six. Seven eight nine."
    assert D.trim_to_words(text, 6) == ("One two three. Four five six.", True)
    assert D.trim_to_words(text, 100) == (text, False)
    cut, trimmed = D.trim_to_words("a b c d e f g h", 3)
    assert trimmed and cut.startswith("a b c")


def test_budget_assignment_and_target_fits_hint():
    short = "Gout is a form of arthritis."
    long_ = " ".join(["word"] * 500) + "."
    assert D.assign_budget(short, TIERS, "k", 0, mix_prob=0.0) == 64
    assert D.assign_budget(long_, TIERS, "k", 0, mix_prob=0.0) == 288
    ex = D.format_example({"doc_id": "d", "source": "", "qtype": "", "question": "Q?", "answer": long_}, TIERS, 0, 0.0)
    assert ex["trimmed"] and len(ex["target"].split()) - 1 <= budget_words(ex["budget"])
    assert ex["target"].startswith("Answer: ")


def test_mix_prob_produces_smaller_budgets():
    ans = " ".join(["w"] * 150)  # fits 288 only
    budgets = {D.assign_budget(ans, TIERS, f"k{i}", 0, mix_prob=1.0) for i in range(50)}
    assert budgets <= {64, 160} and budgets


def test_eval_prompts_format():
    rows = [{"doc_id": f"d{i}", "qtype": "symptoms", "question": f"Q{i}?", "answer": "A."} for i in range(5)]
    ev = D.to_eval_prompts(rows, 3, 0)["prompts"]
    assert len(ev) == 3 and ev[0]["expected_risk"] is None and ev[0]["reference_answer"] == "A."


def test_prompt_builder_includes_budget_hint():
    msgs = build_messages("What is gout?", 160)
    assert msgs[0]["role"] == "system" and str(budget_words(160)) in msgs[1]["content"]
    assert format_target(" x ") == "Answer: x"


def test_rouge_l():
    assert rouge_l_f1("gout is arthritis", "gout is arthritis") == 1.0
    assert rouge_l_f1("", "gout") == 0.0
    assert 0 < rouge_l_f1("gout is a disease", "gout is a form of arthritis") < 1
    s, m = score_item("x", {"key_facts": [], "reference_answer": "x"})
    assert m == "rouge_l_f1" and s == 1.0
    s, m = score_item("x", {})
    assert m == "none" and math.isnan(s)
