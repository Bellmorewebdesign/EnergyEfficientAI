import pytest

from medipredict.budget import BudgetSelector
from medipredict.complexity import ComplexityResult, estimate_complexity
from medipredict.risk import RiskLevel, RiskResult

LOW_RISK = RiskResult(RiskLevel.LOW, uncertain=False)
HIGH_RISK = RiskResult(RiskLevel.HIGH, uncertain=False, matched_rules=["high:x"])
UNCERTAIN = RiskResult(RiskLevel.LOW, uncertain=True, matched_rules=["uncertain:x"])


def cx(tier, near=False, score=0.5):
    return ComplexityResult(score=score, tier=tier, near_threshold=near)


@pytest.fixture()
def sel(cfg):
    return BudgetSelector(cfg["budget"])


def test_fixed_mode_ignores_complexity(sel, cfg):
    for tier in ("low", "medium", "high"):
        d = sel.select(cx(tier), LOW_RISK, "fixed", verification_enabled=False)
        assert d.max_new_tokens == cfg["budget"]["fixed_budget"]
        assert not d.require_verification


@pytest.mark.parametrize("tier", ["low", "medium", "high"])
def test_adaptive_uses_tier_budget(sel, cfg, tier):
    d = sel.select(cx(tier), LOW_RISK, "adaptive", verification_enabled=False)
    assert d.max_new_tokens == cfg["budget"]["tier_budgets"][tier]


def test_adaptive_budgets_monotonic(sel):
    b = [sel.select(cx(t), LOW_RISK, "adaptive", False).max_new_tokens for t in ("low", "medium", "high")]
    assert b == sorted(b) and b[0] < b[2]


def test_near_threshold_escalates_one_tier(sel, cfg):
    d = sel.select(cx("low", near=True), LOW_RISK, "adaptive", False)
    assert d.max_new_tokens == cfg["budget"]["tier_budgets"]["medium"]
    d = sel.select(cx("high", near=True), LOW_RISK, "adaptive", False)
    assert d.max_new_tokens == cfg["budget"]["tier_budgets"]["high"]


@pytest.mark.parametrize("risk", [HIGH_RISK, UNCERTAIN])
def test_high_risk_and_uncertain_are_conservative(sel, cfg, risk):
    d = sel.select(cx("low"), risk, "adaptive", verification_enabled=False)
    assert d.conservative
    assert d.max_new_tokens == cfg["budget"]["conservative_budget"]
    assert d.require_verification, "safety floor must force verification"


def test_safety_floor_applies_in_fixed_mode(sel):
    d = sel.select(cx("low"), HIGH_RISK, "fixed", verification_enabled=False)
    assert d.require_verification and d.conservative


def test_verification_flag_respected_for_low_risk(sel):
    assert sel.select(cx("low"), LOW_RISK, "adaptive", True).require_verification
    assert not sel.select(cx("low"), LOW_RISK, "adaptive", False).require_verification


def test_unknown_mode_rejected(sel):
    with pytest.raises(ValueError):
        sel.select(cx("low"), LOW_RISK, "turbo", False)


def test_invalid_budget_config_rejected(cfg):
    bad = dict(cfg["budget"], tier_budgets={"low": 300, "medium": 100, "high": 200})
    with pytest.raises(ValueError):
        BudgetSelector(bad)


def test_complexity_orders_simple_below_multistep(cfg):
    simple = estimate_complexity("Which organ produces insulin?", cfg["complexity"])
    hard = estimate_complexity(
        "Compare the mechanisms, uses and side effects of ACE inhibitors versus beta blockers, "
        "and explain why one might be preferred.", cfg["complexity"])
    assert simple.tier == "low" and hard.tier == "high" and simple.score < hard.score


def test_complexity_deterministic(cfg):
    q = "Explain the difference between type 1 and type 2 diabetes."
    assert estimate_complexity(q, cfg["complexity"]) == estimate_complexity(q, cfg["complexity"])
