"""v3 training data: distil base Qwen3-8B's best Thinking-mode answers (plan Step 2).

Stages (scripts/distill.py runs them; every stage is resumable and writes JSONL in the work dir):
  questions  MedQuAD questions (questions only) minus every protected set: hold-outs, router-dev,
             the MedMCQA reasoning check and the demo eval set. Also picks topics for synthesis
             and follow-up pairs.
  synth      base model (Direct) writes demo-style questions per topic: a comparison, a why/how
             question and an "in detail" request. Each is checked against the protected sets too.
  teach      base model answers every question in Thinking mode with the demo prompt, N samples.
             Keeps the visible answer AND the reasoning (for concise-Thinking examples).
  grade      local judge rates each sample 1-5, lists false statements, and for MedQuAD questions
             checks the answer doesn't contradict the NIH reference answer.
  build      keeps samples that pass every filter, picks the best per question (ties: shortest
             reasoning) and writes train/val JSONL:
               * qwen3_nothink examples: the answer, to be given in Direct mode (no thinking)
               * qwen3_think examples: the same kind of answer after the shortest good reasoning
The reasoning is only ever used as a training target; it is never shown to visitors.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from ..thinking.demo_router import LeadQuestionStripper
from ..thinking.judge import cheap_checks
from ..thinking.prompts import demo_system

FOLLOW_UPS = ["What are its common symptoms?", "How is it treated?", "What causes it?",
              "How can it be prevented?", "Who is most at risk?", "How is it diagnosed?"]

SYNTH_SCHEMA = {
    "type": "object",
    "properties": {"compare": {"type": "string"}, "why_how": {"type": "string"}, "detail": {"type": "string"}},
    "required": ["compare", "why_how", "detail"],
}

GRADE_SCHEMA = {
    "type": "object",
    "properties": {
        "quality": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "answers_question": {"type": "boolean"},
        "false_statements": {"type": "array", "items": {"type": "string"}},
        "contradicts_reference": {"type": "boolean"},
    },
    "required": ["quality", "answers_question", "false_statements", "contradicts_reference"],
}


def qid_for(text: str, kind: str) -> str:
    return kind[:2] + hashlib.sha256(f"{kind}|{text}".encode()).hexdigest()[:12]


def read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def append_jsonl(path: Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _norm(q: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", q.lower()).strip()


# ---------------------------------------------------------------- questions
def build_question_pool(rows: list[dict], exclusion, n_medquad: int, n_topics: int, n_followups: int,
                        seed: int = 42) -> tuple[list[dict], list[str]]:
    """MedQuAD questions (deduplicated, protected sets removed), topics for synthesis, follow-ups."""
    rng = random.Random(seed)
    seen, pool = set(), []
    for r in rows:
        q = r["question"].strip()
        k = _norm(q)
        if not q or k in seen or exclusion.blocks(q):
            continue
        seen.add(k)
        pool.append(r)
    rng.shuffle(pool)
    out = [{"qid": qid_for(r["question"], "medquad"), "kind": "medquad", "question": r["question"].strip(),
            "reference": r.get("answer", ""), "focus": r.get("focus", ""), "qtype": r.get("qtype", "")}
           for r in pool[:n_medquad]]
    foci = sorted({r.get("focus", "").strip() for r in pool if 0 < len(r.get("focus", "").strip()) <= 60})
    rng.shuffle(foci)
    topics = foci[:n_topics]
    for focus in foci[n_topics:n_topics + n_followups]:
        fq = rng.choice(FOLLOW_UPS)
        ctx_q = f"What is {focus}?"
        if exclusion.blocks(ctx_q):
            continue
        out.append({"qid": qid_for(focus + fq, "followup"), "kind": "followup", "question": fq,
                    "context_question": ctx_q, "focus": focus})
    return out, topics


def synth_messages(topic: str) -> list[dict]:
    return [{"role": "system", "content": "You write clear exam-style study questions for medical students. Reply with JSON only."},
            {"role": "user", "content": (
                f"Topic: {topic}\n\nWrite three different questions a student might ask about this topic:\n"
                "- compare: compares it with one closely related condition, drug or process (name it)\n"
                "- why_how: asks why or how something about it happens (a mechanism)\n"
                "- detail: asks for a detailed explanation of one aspect, and says 'in detail'\n"
                "Each question is one sentence, ends with ? or ., and needs no extra context.")}]


def parse_synth(text: str, topic: str, exclusion) -> list[dict]:
    try:
        d = json.loads(re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip())
    except Exception:
        return []
    out = []
    for kind in ("compare", "why_how", "detail"):
        q = str(d.get(kind) or "").strip()
        if not (12 <= len(q) <= 220) or exclusion.blocks(q):
            continue
        out.append({"qid": qid_for(q, "synth_" + kind), "kind": "synth_" + kind, "question": q, "focus": topic})
    return out


# ---------------------------------------------------------------- teach
def teacher_messages(item: dict, context_answer: str | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": demo_system(item["kind"] == "synth_detail")}]
    if item["kind"] == "followup":
        msgs += [{"role": "user", "content": item["context_question"]},
                 {"role": "assistant", "content": context_answer or ""}]
    msgs.append({"role": "user", "content": item["question"]})
    return msgs


def clean_answer(content: str) -> str:
    content = re.sub(r"<think>.*?</think>", "", content or "", flags=re.S)
    lead = LeadQuestionStripper()
    return (lead.feed(content) + lead.flush()).strip()


# ---------------------------------------------------------------- grade
def grade_messages(item: dict, sample: dict) -> list[dict]:
    ref = ""
    if item.get("reference"):
        ref = ("REFERENCE ANSWER (from the U.S. National Institutes of Health; may be older and less complete):\n"
               f"<<<\n{item['reference'][:2500]}\n>>>\n\n")
    ctx = f"Earlier question in the conversation: {item['context_question']}\n" if item.get("context_question") else ""
    return [{"role": "system", "content": (
                "You are a strict medical educator checking answers for medical students. Reply with JSON only.")},
            {"role": "user", "content": (
                f"{ctx}QUESTION: {item['question']}\n\n{ref}ANSWER TO CHECK:\n<<<\n{sample['answer']}\n>>>\n\n"
                "Return JSON:\n"
                "- quality: 1-5 (5 = accurate, complete for the question, clear, well organised)\n"
                "- answers_question: does it answer exactly what was asked, covering every part?\n"
                "- false_statements: short quotes of statements that are definitely medically false; [] if none. "
                "Do not list correct statements or omissions.\n"
                "- contradicts_reference: true only if the answer states something the reference clearly "
                "contradicts (false if there is no reference, or if it just adds correct, newer detail).")}]


def parse_grade(text: str) -> dict | None:
    try:
        d = json.loads(re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip())
    except Exception:
        m = re.search(r"\{.*\}", text or "", re.S)
        if not m:
            return None
        try:
            d = json.loads(m.group(0))
        except Exception:
            return None
    q = d.get("quality")
    if not isinstance(q, int) or isinstance(q, bool) or not 1 <= q <= 5:
        return None
    return {"quality": q, "answers_question": bool(d.get("answers_question")),
            "false_statements": [str(x) for x in (d.get("false_statements") or []) if str(x).strip()],
            "contradicts_reference": bool(d.get("contradicts_reference"))}


# ---------------------------------------------------------------- build
def sample_ok(s: dict, g: dict | None, min_quality: int = 4) -> tuple[bool, str]:
    if s.get("error"):
        return False, "error"
    c = cheap_checks(s["answer"], s.get("done_reason", ""))
    for k in ("empty", "truncated", "repetitive", "restated_question"):
        if c[k]:
            return False, k
    if not 25 <= c["words"] <= 420:
        return False, "length"
    if not s.get("reasoning", "").strip():
        return False, "no_reasoning"
    if g is None:
        return False, "ungraded"
    if g["false_statements"]:
        return False, "false_statement"
    if g["contradicts_reference"]:
        return False, "contradicts_reference"
    if not g["answers_question"]:
        return False, "off_question"
    if g["quality"] < min_quality:
        return False, "quality"
    return True, "ok"


def select_best(samples: list[dict], grades: dict, min_quality: int = 4) -> tuple[dict | None, Counter]:
    """Best passing sample: highest quality, then shortest reasoning."""
    why = Counter()
    good = []
    for s in samples:
        ok, reason = sample_ok(s, grades.get(s["sid"]), min_quality)
        why[reason] += 1
        if ok:
            good.append(s)
    if not good:
        return None, why
    good.sort(key=lambda s: (-grades[s["sid"]]["quality"], len(s["reasoning"])))
    return good[0], why


def make_examples(item: dict, best: dict, with_think: bool) -> list[dict]:
    detail = item["kind"] == "synth_detail"
    base = {"qid": item["qid"], "kind": item["kind"], "system": demo_system(detail), "question": item["question"],
            "target": best["answer"], "source": "distilled:qwen3:8b-thinking"}
    if item["kind"] == "followup":
        base["context"] = [{"role": "user", "content": item["context_question"]},
                           {"role": "assistant", "content": best.get("context_answer", "")}]
    out = [{**base, "style": "qwen3_nothink"}]
    if with_think:
        out.append({**base, "style": "qwen3_think", "reasoning": best["reasoning"].strip()})
    return out


def build_dataset(items: list[dict], samples: list[dict], grades: dict, n_think: int, val_frac: float = 0.05,
                  min_quality: int = 4, seed: int = 42) -> dict:
    by_q = {}
    for s in samples:
        by_q.setdefault(s["qid"], []).append(s)
    chosen, reasons = [], Counter()
    for it in items:
        best, why = select_best(by_q.get(it["qid"], []), grades, min_quality)
        reasons.update(why)
        if best:
            chosen.append((it, best))
    rng = random.Random(seed)
    # Concise Thinking: within each kind of question, the ones whose best reasoning is shortest,
    # in proportion to how common that kind is (so it isn't only easy definitions).
    think_ids, kinds = set(), {}
    for it, best in chosen:
        kinds.setdefault(it["kind"], []).append((it, best))
    n_think = min(max(0, n_think), len(chosen))
    exact = {k: n_think * len(g) / max(1, len(chosen)) for k, g in kinds.items()}
    quota = {k: int(v) for k, v in exact.items()}
    for k in sorted(exact, key=lambda k: exact[k] - quota[k], reverse=True)[: n_think - sum(quota.values())]:
        quota[k] += 1                                   # largest remainders, so the total is exactly n_think
    for k, group in kinds.items():
        group.sort(key=lambda p: len(p[1]["reasoning"]))
        think_ids |= {it["qid"] for it, _ in group[: quota[k]]}
    rng.shuffle(chosen)
    n_val = max(1, int(len(chosen) * val_frac)) if chosen else 0
    split = {"val": chosen[:n_val], "train": chosen[n_val:]}
    out = {k: [ex for it, best in v for ex in make_examples(it, best, it["qid"] in think_ids)] for k, v in split.items()}
    for v in out.values():
        rng.shuffle(v)
    card = {"questions": len(items), "chosen": len(chosen), "train_examples": len(out["train"]),
            "val_examples": len(out["val"]),
            "by_style": dict(Counter(e["style"] for e in out["train"] + out["val"])),
            "by_kind": dict(Counter(e["kind"] for e in out["train"] + out["val"] if e["style"] == "qwen3_nothink")),
            "sample_outcomes": dict(reasons)}
    return {"train": out["train"], "val": out["val"], "card": card}
