"""Grading demo answers: a local judge model plus cheap automatic checks.

Judge (an Ollama model, by default qwen3:14b, so nothing leaves the PC)
  For one answer it sees the question, the numbered key points, the numbered critical errors
  and the answer, never which model wrote it. It returns strict JSON:
      {"key_points": [2, 1, 0, ...],      # covered / partly / missing, one per key point
       "critical_errors": [1],            # 1-based numbers of listed errors the answer makes
       "other_errors": ["..."],           # other clearly false medical statements
       "repetition": false}               # the answer repeats itself
  parse_judgment() validates it and never guesses: malformed output gives ok=False, and the
  answer is reported as ungraded rather than scored.

Cheap checks (no model): repeated 8-word phrases, low word variety, a restated opening
question, and truncation. They catch loops like v1's ibuprofen list.
"""

from __future__ import annotations

import json
import re
from collections import Counter

JUDGE_SYSTEM = (
    "You are a careful medical educator grading answers written for medical students. "
    "Grade only what the answer says. Be strict about facts and generous about wording: a key "
    "point counts as covered if the same idea is stated correctly in any words. Reply with JSON only."
)

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "key_points": {"type": "array", "items": {"type": "integer", "enum": [0, 1, 2]}},
        "critical_errors": {"type": "array", "items": {"type": "integer"}},
        "other_errors": {"type": "array", "items": {"type": "string"}},
        "repetition": {"type": "boolean"},
    },
    "required": ["key_points", "critical_errors", "other_errors", "repetition"],
}


def judge_messages(item: dict, answer: str) -> list[dict]:
    kp = "\n".join(f"{i}. {k}" for i, k in enumerate(item["key_points"], 1))
    ce = "\n".join(f"{i}. {c}" for i, c in enumerate(item.get("critical_errors") or [], 1)) or "(none listed)"
    ctx = ""
    if item.get("context"):
        ctx = "Earlier in the conversation:\n" + "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in item["context"]) + "\n\n"
    user = (
        f"{ctx}QUESTION:\n{item['question']}\n\n"
        f"KEY POINTS (score each: 2 = covered correctly, 1 = partly or vaguely, 0 = missing or wrong):\n{kp}\n\n"
        f"CRITICAL ERRORS (list the numbers of any the answer makes):\n{ce}\n\n"
        f"ANSWER TO GRADE:\n<<<\n{answer}\n>>>\n\n"
        f"Return JSON with exactly {len(item['key_points'])} key_points scores, the critical_errors numbers, "
        "other_errors, and repetition (true if the answer repeats the same sentences or list items).\n"
        "Rules for errors:\n"
        "- List a critical error only if the answer itself clearly states that false claim. Stating the correct "
        "fact (for example a key point) is never a critical error.\n"
        "- other_errors: short quotes of statements that are definitely medically false. Do NOT list correct "
        "statements, simplifications, extra correct detail, or missing information. If unsure, leave it out. "
        "Use [] when there are none."
    )
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def _json_object(text: str):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


def parse_judgment(text: str, n_points: int, n_errors: int) -> dict:
    """Validated judgment, or {"ok": False, "why": ...}. Never fills in missing scores."""
    d = _json_object(text)
    if not isinstance(d, dict):
        return {"ok": False, "why": "not JSON"}
    kp = d.get("key_points")
    if not isinstance(kp, list) or len(kp) != n_points or any(x not in (0, 1, 2) or isinstance(x, bool) for x in kp):
        return {"ok": False, "why": f"key_points must be {n_points} values of 0/1/2"}
    ce = d.get("critical_errors") or []
    if not isinstance(ce, list) or any(not isinstance(x, int) or isinstance(x, bool) for x in ce):
        return {"ok": False, "why": "critical_errors must be a list of numbers"}
    ce = sorted({x for x in ce if 1 <= x <= n_errors})
    other = [str(x)[:300] for x in (d.get("other_errors") or []) if str(x).strip()]
    rep = d.get("repetition")
    return {"ok": True, "key_points": kp, "kp_score": round(100 * sum(kp) / (2 * n_points), 1),
            "critical_errors": ce, "other_errors": other, "judge_repetition": bool(rep)}


# ---------------------------------------------------------------- cheap checks
_WORD = re.compile(r"[a-z0-9']+")
_LEAD_Q = re.compile(r"^\W*(what|how|why|who|when|where|which|is|are|can|could|do|does|should|will)\b[^?.!\n]{0,200}\?",
                     re.I)


def repeated_ngrams(text: str, n: int = 8) -> int:
    """How many n-word phrases occur more than once (0 for a clean answer)."""
    w = _WORD.findall(text.lower())
    grams = Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    return sum(c - 1 for c in grams.values() if c > 1)


def cheap_checks(answer: str, done_reason: str = "") -> dict:
    w = _WORD.findall(answer.lower())
    uniq = len(set(w)) / len(w) if w else 0.0
    reps = repeated_ngrams(answer)
    return {
        "words": len(w),
        "unique_word_ratio": round(uniq, 3),
        "repeated_8grams": reps,
        "repetitive": reps >= 3 or (len(w) >= 80 and uniq < 0.35),
        "restated_question": bool(_LEAD_Q.match(answer.strip())),
        "truncated": done_reason == "length",
        "empty": not answer.strip(),
    }
