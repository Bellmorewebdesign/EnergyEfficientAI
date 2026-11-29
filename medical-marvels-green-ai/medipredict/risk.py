"""2. Transparent clinical-risk *test* classifier.

Rule-based keyword/regex matching only. It exists to route test prompts towards
conservative handling; it is NOT a validated triage tool. Each decision reports
the exact rule names that fired.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum


class RiskLevel(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"


@dataclass(frozen=True)
class RiskResult:
    level: RiskLevel
    uncertain: bool
    matched_rules: list = field(default_factory=list)

    @property
    def conservative(self) -> bool:
        return self.level == RiskLevel.HIGH or self.uncertain


def _matches(rules: dict, text: str) -> list[str]:
    return [name for name, pattern in rules.items() if re.search(pattern, text, re.IGNORECASE)]


def classify_risk(text: str, cfg: dict) -> RiskResult:
    high = _matches(cfg["high_risk_rules"], text)
    moderate = _matches(cfg["moderate_risk_rules"], text)
    uncertain_rules = _matches(cfg["uncertainty_rules"], text)

    n_words = len(text.split())
    if n_words < cfg.get("min_words_for_certainty", 0):
        uncertain_rules.append("too_short_or_vague")

    if high:
        level = RiskLevel.HIGH
    elif moderate:
        level = RiskLevel.MODERATE
    else:
        level = RiskLevel.LOW

    matched = [f"high:{r}" for r in high] + [f"moderate:{r}" for r in moderate]
    matched += [f"uncertain:{r}" for r in uncertain_rules]
    return RiskResult(level=level, uncertain=bool(uncertain_rules), matched_rules=matched)
