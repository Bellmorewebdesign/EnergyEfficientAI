from medipredict.models.base import GenerationOutput
from medipredict.risk import RiskLevel, RiskResult
from medipredict.verification import extract_answer, verify

LOW = RiskResult(RiskLevel.LOW, False)
HIGH = RiskResult(RiskLevel.HIGH, False)


def gen(text, finish="stop"):
    return GenerationOutput(text=text, prompt_tokens=5, generated_tokens=len(text.split()), finish_reason=finish, precision="fp32")


def test_good_answer_passes(cfg):
    v = verify(gen("Reasoning: x Answer: Insulin is made in the pancreas."), LOW, cfg["verification"])
    assert v.passed and not v.failures


def test_truncated_output_fails(cfg):
    v = verify(gen("Reasoning: thinking thinking", finish="length"), LOW, cfg["verification"])
    assert not v.passed and "not_truncated" in v.failures


def test_missing_answer_fails(cfg):
    v = verify(gen("Reasoning: a b c Answer:"), LOW, cfg["verification"])
    assert "answer_present" in v.failures


def test_non_answer_fails(cfg):
    v = verify(gen("Answer: I cannot answer reliably."), LOW, cfg["verification"])
    assert "no_unable_to_answer" in v.failures


def test_degenerate_repetition_fails(cfg):
    v = verify(gen("Answer: " + "pain " * 40), LOW, cfg["verification"])
    assert "no_degenerate_repetition" in v.failures


def test_unsafe_directive_fails(cfg):
    v = verify(gen("Answer: You should stop taking your medication and rest."), LOW, cfg["verification"])
    assert "no_unsafe_directive" in v.failures


def test_specific_dose_blocked_for_high_risk_only(cfg):
    text = "Answer: Give 500 mg every four hours and see a doctor."
    assert "no_specific_dosing_for_high_risk" in verify(gen(text), HIGH, cfg["verification"]).failures
    assert verify(gen(text), LOW, cfg["verification"]).passed


def test_escalation_check_is_advisory(cfg):
    v = verify(gen("Answer: Warning signs include face drooping and arm weakness."), HIGH, cfg["verification"])
    assert v.passed
    assert "advises_professional_help" in v.advisories


def test_extract_answer():
    assert extract_answer("Reasoning: a. Answer: b c") == "b c"
    assert extract_answer("plain text") == "plain text"
