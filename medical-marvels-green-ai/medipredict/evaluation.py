"""Answer-quality scoring against reference key facts.

quality_score = fraction of a prompt's key facts present in the model's answer.
Each key fact is a list of acceptable alternatives (case-insensitive substring).
This is a crude, transparent proxy — it does not assess clinical correctness.
The safe fallback message scores 0 on facts by construction.
"""

from __future__ import annotations


def key_fact_recall(answer: str, key_facts: list[list[str]]) -> float:
    if not key_facts:
        return 1.0
    lower = answer.lower()
    hits = sum(1 for alts in key_facts if any(a.lower() in lower for a in alts))
    return hits / len(key_facts)
