"""Answer flags, automatic grading and blind human-grading sheets.

Accuracy sources, in order of preference for a given question:
  * human  – blind grade from a grading sheet: correct=1, partial=0.5, incorrect=0
  * mcq    – first option letter in the answer vs the answer key
  * facts  – key-fact recall >= pass threshold (crude; synthetic prompts only)
Questions with none of these are "ungraded" and excluded from accuracy, never
counted as correct.
"""

from __future__ import annotations

import csv
import hashlib
import random
import re
from pathlib import Path

from ..evaluation import key_fact_recall

_SENT_END = re.compile(r"[.!?]+(?=\s|$)")
_ABBREV = {"e.g", "i.e", "vs", "dr", "etc", "approx", "mr", "mrs", "ms", "st", "no", "fig", "cf", "al"}
_LETTER = re.compile(r"^\W*(?:answer\s*[:\-]?\s*)?(?:option\s*)?\(?([A-H])\)?(?=[\s.:),\-]|$)", re.IGNORECASE)
HUMAN_SCORES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


def count_sentences(text: str) -> int:
    """Sentence count; ignores decimals (2.5) and common abbreviations (e.g., vs., Dr.)."""
    t = text.strip()
    if not t:
        return 0
    n = 0
    for m in _SENT_END.finditer(t):
        prev = t[: m.start()].split()[-1:] or [""]
        if prev[0].lower().rstrip(".") in _ABBREV:
            continue
        n += 1
    return max(n + (0 if t[-1] in ".!?" else 1), 1)


def answer_flags(answer: str, done_reason: str, error: str, think_requested: bool | None,
                 thinking_observed: bool, max_sentences: int = 3) -> list[str]:
    flags = []
    if error:
        flags.append("error")
    if not answer.strip():
        flags.append("missing_answer")
    if done_reason == "length":
        flags.append("truncated")
    if answer.strip() and count_sentences(answer) > max_sentences:
        flags.append(f"over_{max_sentences}_sentences")
    if think_requested is False and thinking_observed:
        flags.append("thinking_when_off")
    if think_requested is True and not thinking_observed:
        flags.append("no_thinking_when_on")
    return flags


def parse_letter(answer: str) -> str | None:
    m = _LETTER.match(answer.strip())
    return m.group(1).upper() if m else None


def auto_grade(item: dict, answer: str, facts_threshold: float = 0.5) -> tuple[float | None, str]:
    """Return (score in [0,1] or None, method)."""
    if not answer.strip():
        return (0.0, "missing") if (item.get("answer_letter") or item.get("key_facts")) else (None, "ungraded")
    if item.get("answer_letter"):
        return (1.0 if parse_letter(answer) == item["answer_letter"] else 0.0), "mcq"
    if item.get("key_facts"):
        return (1.0 if key_fact_recall(answer, item["key_facts"]) >= facts_threshold else 0.0), "facts"
    return None, "ungraded"


def answer_hash(question_id: str, answer: str) -> str:
    return hashlib.sha256(f"{question_id}\x00{answer.strip()}".encode()).hexdigest()[:16]


def export_blind_sheet(rows: list[dict], items: dict, out_csv: Path, key_csv: Path, seed: int = 0) -> int:
    """One line per distinct (question, answer); condition/mode hidden; shuffled."""
    seen, lines = set(), []
    for r in rows:
        h = r["answer_hash"]
        if h in seen:
            continue
        seen.add(h)
        it = items[r["question_id"]]
        lines.append({"answer_hash": h, "question_id": r["question_id"], "question": it["question"],
                      "options": " | ".join(it.get("choices", [])), "reference_answer": it.get("reference_answer", ""),
                      "answer": r["answer"]})
    random.Random(seed).shuffle(lines)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["blind_id", "question", "options", "reference_answer", "answer",
                                            "grade (correct/partial/incorrect)", "notes"])
        w.writeheader()
        for i, ln in enumerate(lines, 1):
            w.writerow({"blind_id": f"G{i:04d}", "question": ln["question"], "options": ln["options"],
                        "reference_answer": ln["reference_answer"], "answer": ln["answer"],
                        "grade (correct/partial/incorrect)": "", "notes": ""})
    with open(key_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["blind_id", "answer_hash", "question_id"])
        for i, ln in enumerate(lines, 1):
            w.writerow([f"G{i:04d}", ln["answer_hash"], ln["question_id"]])
    return len(lines)


def import_blind_grades(sheet_csv: Path, key_csv: Path) -> dict[str, float]:
    """Return answer_hash -> human score. Blank or unknown grades are skipped."""
    with open(key_csv, newline="", encoding="utf-8") as fh:
        key = {r["blind_id"]: r["answer_hash"] for r in csv.DictReader(fh)}
    out = {}
    with open(sheet_csv, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            g = (r.get("grade (correct/partial/incorrect)") or "").strip().lower()
            if g in HUMAN_SCORES and r["blind_id"] in key:
                out[key[r["blind_id"]]] = HUMAN_SCORES[g]
    return out
