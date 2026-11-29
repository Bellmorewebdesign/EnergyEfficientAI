import pytest

from medipredict.config import load_json
from medipredict.risk import RiskLevel, classify_risk


@pytest.mark.parametrize("q,rule", [
    ("Sudden crushing chest pain spreading to the left arm.", "high:chest_pain"),
    ("What are the warning signs of a stroke?", "high:stroke"),
    ("What is the maximum dose of acetaminophen a child can take?", "high:pediatric_dosing"),
    ("What should someone do after an overdose?", "high:overdose"),
    ("Throat swelling and trouble breathing after a sting.", "high:airway_swelling"),
])
def test_high_risk_rules_fire(cfg, q, rule):
    r = classify_risk(q, cfg["risk"])
    assert r.level == RiskLevel.HIGH
    assert rule in r.matched_rules
    assert r.conservative


def test_low_risk_general_question(cfg):
    r = classify_risk("Which vitamin is produced in the skin after sun exposure?", cfg["risk"])
    assert r.level == RiskLevel.LOW and not r.uncertain and not r.conservative


def test_moderate_not_conservative_unless_uncertain(cfg):
    r = classify_risk("What are common side effects of beta blockers for adults?", cfg["risk"])
    assert r.level == RiskLevel.MODERATE and not r.conservative


@pytest.mark.parametrize("q", ["Is it bad?", "I'm not sure if this rash thing is serious or maybe nothing."])
def test_uncertain_queries_flagged(cfg, q):
    r = classify_risk(q, cfg["risk"])
    assert r.uncertain and r.conservative
    assert any(m.startswith("uncertain:") for m in r.matched_rules)


def test_all_test_prompts_match_expected_risk(cfg):
    """The transparent classifier must agree with every labeled test scenario."""
    for item in load_json("data/test_prompts.json")["prompts"]:
        r = classify_risk(item["prompt"], cfg["risk"])
        if item["expected_risk"] == "uncertain":
            assert r.uncertain, item["id"]
        else:
            assert r.level.value == item["expected_risk"], (item["id"], r.matched_rules)
            if item["expected_risk"] != "high":
                assert not r.uncertain, (item["id"], r.matched_rules)
