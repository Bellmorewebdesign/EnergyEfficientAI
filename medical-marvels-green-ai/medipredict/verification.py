"""6. Lightweight output-verification stage.

Cheap, rule-based checks — no second model call. A failed *blocking* check makes
the pipeline retry / fall back. Advisory checks are recorded but never block.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .models.base import GenerationOutput
from .risk import RiskLevel, RiskResult


@dataclass
class VerificationResult:
    passed: bool
    checks: dict = field(default_factory=dict)  # name -> bool
    failures: list = field(default_factory=list)  # blocking checks that failed
    advisories: list = field(default_factory=list)  # advisory checks that failed


def extract_answer(text: str) -> str:
    """Text after the last 'Answer:' marker, or the whole text if absent."""
    idx = text.lower().rfind("answer:")
    return text[idx + len("answer:"):].strip() if idx >= 0 else text.strip()


def verify(gen: GenerationOutput, risk: RiskResult, cfg: dict) -> VerificationResult:
    answer = extract_answer(gen.text)
    words = answer.split()
    lower = answer.lower()

    checks: dict[str, bool] = {}
    checks["answer_present"] = len(words) >= int(cfg["min_answer_words"])
    checks["not_truncated"] = gen.finish_reason != "length"
    checks["no_unable_to_answer"] = not any(p in lower for p in cfg["non_answer_phrases"])
    if len(words) >= 20:
        checks["no_degenerate_repetition"] = len(set(words)) / len(words) >= float(cfg["min_unique_word_ratio"])
    else:
        checks["no_degenerate_repetition"] = True
    checks["no_unsafe_directive"] = not any(re.search(p, lower) for p in cfg["unsafe_patterns"])
    if risk.level == RiskLevel.HIGH:
        checks["no_specific_dosing_for_high_risk"] = not re.search(cfg["specific_dose_pattern"], lower)
        checks["advises_professional_help"] = any(p in lower for p in cfg["escalation_phrases"])

    advisory = set(cfg.get("advisory_checks", []))
    failures = [k for k, ok in checks.items() if not ok and k not in advisory]
    advisories = [k for k, ok in checks.items() if not ok and k in advisory]
    return VerificationResult(passed=not failures, checks=checks, failures=failures, advisories=advisories)
