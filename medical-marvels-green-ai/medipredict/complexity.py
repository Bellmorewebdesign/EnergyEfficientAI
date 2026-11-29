"""1. Query complexity estimator.

A transparent, feature-weighted heuristic. Every feature, cap and weight lives in
the config so the score for any query can be reproduced by hand.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'.\-]*")


@dataclass(frozen=True)
class ComplexityResult:
    score: float  # 0.0 (trivial) .. 1.0 (very complex)
    tier: str  # "low" | "medium" | "high"
    near_threshold: bool  # score is within `margin` of a tier boundary
    features: dict = field(default_factory=dict)


def extract_features(text: str, cfg: dict) -> dict:
    lower = text.lower()
    words = WORD_RE.findall(lower)
    clause_markers = cfg["clause_markers"]
    reasoning_cues = cfg["reasoning_cues"]
    domain_terms = cfg["domain_terms"]

    def count_phrases(phrases: list[str], whole_word: bool = True) -> int:
        # whole_word=False allows suffixes, e.g. "mechanism" matches "mechanisms".
        end = r"\b" if whole_word else ""
        return sum(len(re.findall(r"\b" + re.escape(p) + end, lower)) for p in phrases)

    return {
        "n_words": len(words),
        "n_questions": max(text.count("?"), 1 if words else 0),
        "n_clauses": text.count(",") + text.count(";") + count_phrases(clause_markers),
        "reasoning_cues": count_phrases(reasoning_cues, whole_word=False),
        "domain_terms": count_phrases(domain_terms, whole_word=False),
        "numbers": len(re.findall(r"\b\d+(?:\.\d+)?\b", lower)),
    }


def score_features(features: dict, cfg: dict) -> float:
    weights = cfg["weights"]
    caps = cfg["caps"]
    total_w = sum(weights.values())
    acc = 0.0
    for name, w in weights.items():
        cap = caps[name]
        acc += w * min(features.get(name, 0) / cap, 1.0)
    return round(acc / total_w, 4) if total_w else 0.0


def tier_for_score(score: float, thresholds: dict) -> str:
    if score >= thresholds["high"]:
        return "high"
    if score >= thresholds["medium"]:
        return "medium"
    return "low"


def estimate_complexity(text: str, cfg: dict) -> ComplexityResult:
    features = extract_features(text, cfg)
    score = score_features(features, cfg)
    thresholds = cfg["tier_thresholds"]
    margin = cfg.get("near_threshold_margin", 0.0)
    near = any(abs(score - t) < margin for t in thresholds.values())
    return ComplexityResult(score, tier_for_score(score, thresholds), near, features)
