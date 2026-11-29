"""Answer-quality scoring.

Two transparent, crude proxies (neither assesses clinical correctness):
  * key_fact_recall – fraction of a prompt's key facts present in the answer
    (each fact = list of acceptable alternatives, case-insensitive substring).
    Used for the hand-written synthetic test prompts.
  * rouge_l_f1 – longest-common-subsequence F1 over lowercase word tokens vs a
    reference answer. Used for held-out MedQuAD items. Rewards overlap with the
    NIH reference text; penalizes both missing and padded content.
The safe fallback message scores ~0 on both by construction.
"""

from __future__ import annotations

import re

_TOK = re.compile(r"[a-z0-9]+")


def key_fact_recall(answer: str, key_facts: list[list[str]]) -> float:
    if not key_facts:
        return 1.0
    lower = answer.lower()
    hits = sum(1 for alts in key_facts if any(a.lower() in lower for a in alts))
    return hits / len(key_facts)


def _lcs_len(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def rouge_l_f1(answer: str, reference: str, max_ref_tokens: int = 400) -> float:
    a = _TOK.findall(answer.lower())
    r = _TOK.findall(reference.lower())[:max_ref_tokens]
    lcs = _lcs_len(a, r)
    if lcs == 0:
        return 0.0
    p, rec = lcs / len(a), lcs / len(r)
    return 2 * p * rec / (p + rec)


def score_item(answer: str, item: dict) -> tuple[float, str]:
    """Return (score, metric_name) for a prompt item."""
    if item.get("key_facts"):
        return key_fact_recall(answer, item["key_facts"]), "key_fact_recall"
    if item.get("reference_answer"):
        return rouge_l_f1(answer, item["reference_answer"]), "rouge_l_f1"
    return float("nan"), "none"
