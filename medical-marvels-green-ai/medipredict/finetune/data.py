"""MedQuAD loading, cleaning, splitting and budget-aware formatting.

MedQuAD (Ben Abacha & Demner-Fushman, 2019; CC BY 4.0) contains consumer-health
question/answer pairs from NIH websites. It contains NO patient records. Three
MedlinePlus subsets ship with answers removed for copyright reasons; those rows
are dropped here because they have no answer.

Pipeline (all deterministic, no randomness that depends on row order):
  load -> clean -> filter -> de-duplicate -> drop items too similar to our
  evaluation prompts -> split by source document (hash-based) -> assign a
  reasoning budget and trim the answer to fit it -> write JSONL.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from ..prompting import budget_words, format_target

_WS = re.compile(r"\s+")
_SENT = re.compile(r"(?<=[.!?])\s+")
_TOKEN = re.compile(r"[a-z0-9]+")


# --------------------------------------------------------------------------- loading
def load_medquad_xml(root: str | Path) -> list[dict]:
    """Parse the official MedQuAD repo layout: <root>/<N_Source_QA>/*.xml."""
    root = Path(root)
    files = sorted(root.rglob("*.xml"))
    if not files:
        raise FileNotFoundError(f"no MedQuAD XML files under {root}")
    rows = []
    for f in files:
        try:
            doc = ET.parse(f).getroot()
        except ET.ParseError:
            continue
        doc_id = f"{doc.get('source', f.parent.name)}:{doc.get('id', f.stem)}"
        focus = (doc.findtext("Focus") or "").strip()
        for pair in doc.iter("QAPair"):
            q = pair.find("Question")
            rows.append({
                "doc_id": doc_id,
                "source": doc.get("source", f.parent.name),
                "url": doc.get("url", ""),
                "focus": focus,
                "qtype": (q.get("qtype") if q is not None else "") or "",
                "question": (q.text if q is not None else "") or "",
                "answer": pair.findtext("Answer") or "",
            })
    return rows


def _pick(cols: list[str], *candidates: str) -> str | None:
    lower = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


def _normalize_columns(records: list[dict]) -> list[dict]:
    if not records:
        return []
    cols = list(records[0].keys())
    qc = _pick(cols, "question", "questions", "input")
    ac = _pick(cols, "answer", "answers", "output", "response")
    if not qc or not ac:
        raise ValueError(f"could not find question/answer columns in {cols}")
    dc = _pick(cols, "document_id", "doc_id", "document_url", "url", "focus_area", "focus")
    sc = _pick(cols, "document_source", "source")
    tc = _pick(cols, "question_type", "qtype")
    out = []
    for i, r in enumerate(records):
        out.append({
            "doc_id": str(r.get(dc) or f"row{i}") if dc else f"row{i}",
            "source": str(r.get(sc) or "") if sc else "",
            "url": str(r.get(_pick(cols, "document_url", "url")) or "") if _pick(cols, "document_url", "url") else "",
            "focus": str(r.get(_pick(cols, "focus_area", "focus")) or "") if _pick(cols, "focus_area", "focus") else "",
            "qtype": str(r.get(tc) or "") if tc else "",
            "question": r.get(qc) or "",
            "answer": r.get(ac) or "",
        })
    return out


def load_medquad_table(path: str | Path) -> list[dict]:
    """CSV or JSONL export with question/answer columns (names auto-detected)."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with open(path, newline="", encoding="utf-8") as fh:
            return _normalize_columns(list(csv.DictReader(fh)))
    with open(path, encoding="utf-8") as fh:
        return _normalize_columns([json.loads(line) for line in fh if line.strip()])


def load_medquad_hf(dataset_id: str, split: str = "train") -> list[dict]:
    """Hugging Face hub copy (needs the `datasets` package and network once)."""
    from datasets import load_dataset

    ds = load_dataset(dataset_id, split=split)
    return _normalize_columns([dict(r) for r in ds])


def load_medquad(source: dict) -> list[dict]:
    kind = source["kind"]
    if kind == "xml":
        return load_medquad_xml(source["path"])
    if kind == "table":
        return load_medquad_table(source["path"])
    if kind == "hf":
        return load_medquad_hf(source["dataset_id"], source.get("split", "train"))
    raise ValueError(f"unknown data source kind {kind!r}")


# --------------------------------------------------------------------------- cleaning
def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = "".join(ch for ch in s if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    s = s.replace(" ?", "?")  # MedQuAD questions often end with " ?"
    return _WS.sub(" ", s).strip()


def tokens(s: str) -> list[str]:
    return _TOKEN.findall(s.lower())


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def clean_and_filter(rows: list[dict], min_q_words: int, min_a_words: int) -> tuple[list[dict], Counter]:
    stats: Counter = Counter()
    seen, out = set(), []
    for r in rows:
        q, a = clean_text(r["question"]), clean_text(r["answer"])
        if not a:
            stats["dropped_empty_answer"] += 1
            continue
        if len(q.split()) < min_q_words or len(a.split()) < min_a_words:
            stats["dropped_too_short"] += 1
            continue
        key = hashlib.sha256((" ".join(tokens(q)) + "||" + " ".join(tokens(a))).encode()).hexdigest()
        if key in seen:
            stats["dropped_duplicate"] += 1
            continue
        seen.add(key)
        out.append({**r, "question": q, "answer": a})
    stats["kept"] = len(out)
    return out, stats


def drop_eval_overlap(rows: list[dict], eval_questions: list[str], threshold: float) -> tuple[list[dict], int]:
    """Remove training rows whose question is near-identical to an evaluation prompt."""
    evals = [set(tokens(q)) for q in eval_questions]
    kept, dropped = [], 0
    for r in rows:
        qt = set(tokens(r["question"]))
        if any(jaccard(qt, e) >= threshold for e in evals):
            dropped += 1
        else:
            kept.append(r)
    return kept, dropped


# --------------------------------------------------------------------------- splitting
def _unit(key: str, seed: int) -> float:
    """Deterministic pseudo-random number in [0, 1) from a key."""
    return int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()[:12], 16) / 16**12


def split_by_document(rows: list[dict], val_frac: float, test_frac: float, seed: int) -> dict[str, list[dict]]:
    """All questions about one source document land in the same split (no leakage)."""
    out = {"train": [], "val": [], "test": []}
    for r in rows:
        u = _unit(r["doc_id"], seed)
        split = "test" if u < test_frac else "val" if u < test_frac + val_frac else "train"
        out[split].append(r)
    return out


# --------------------------------------------------------------------------- budget formatting
def trim_to_words(text: str, max_words: int) -> tuple[str, bool]:
    """Trim at sentence boundaries to <= max_words; cut mid-sentence only if needed."""
    if len(text.split()) <= max_words:
        return text, False
    kept, n = [], 0
    for sent in _SENT.split(text):
        w = len(sent.split())
        if n + w > max_words:
            break
        kept.append(sent)
        n += w
    if not kept:
        return " ".join(text.split()[:max_words]).rstrip(",;:") + "...", True
    return " ".join(kept), True


def assign_budget(answer: str, tier_budgets: dict, key: str, seed: int, mix_prob: float) -> int:
    """Smallest tier whose word cap fits the answer; with prob `mix_prob` a smaller
    tier is chosen instead so the model also learns to compress when asked."""
    budgets = sorted(int(b) for b in tier_budgets.values())
    n = len(answer.split())
    fit = next((b for b in budgets if budget_words(b) >= n), budgets[-1])
    smaller = [b for b in budgets if b < fit]
    if smaller and _unit(key + ":mix", seed) < mix_prob:
        return smaller[int(_unit(key + ":which", seed) * len(smaller))]
    return fit


def format_example(r: dict, tier_budgets: dict, seed: int, mix_prob: float) -> dict:
    key = r["doc_id"] + "|" + r["question"]
    budget = assign_budget(r["answer"], tier_budgets, key, seed, mix_prob)
    target, trimmed = trim_to_words(r["answer"], budget_words(budget))
    return {
        "id": hashlib.sha256(key.encode()).hexdigest()[:16],
        "doc_id": r["doc_id"], "source": r["source"], "qtype": r["qtype"],
        "question": r["question"], "budget": budget, "trimmed": trimmed,
        "target": format_target(target), "reference_answer": r["answer"],
    }


def to_eval_prompts(rows: list[dict], n: int, seed: int) -> dict:
    """Held-out MedQuAD test items in the experiment's prompt-file format."""
    ordered = sorted(rows, key=lambda r: _unit(r["doc_id"] + r["question"], seed))[:n]
    return {
        "_comment": "Held-out MedQuAD test split (CC BY 4.0). Quality = ROUGE-L F1 vs reference answer. "
                    "expected_risk is null: no risk labels exist for these items.",
        "prompts": [{
            "id": f"MQ{i:03d}", "category": f"medquad_{r['qtype'] or 'other'}", "expected_risk": None,
            "prompt": r["question"], "key_facts": [], "reference_answer": r["answer"],
        } for i, r in enumerate(ordered)],
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# --------------------------------------------------------------------------- Qwen3 format (v0.3)
def trim_to_sentences(text: str, n: int) -> tuple[str, bool]:
    """First n sentences (MedQuAD answers are long NIH passages)."""
    sents = [s for s in _SENT.split(text.strip()) if s]
    if len(sents) <= n:
        return text.strip(), False
    return " ".join(sents[:n]), True


_LEAD_LABEL = re.compile(r"^(summary|answer|key points?)\s*:\s*", re.I)
_LEAD_Q = re.compile(r"^(what|how|why|who|when|where|which|is|are|can|could|do|does|should|will)\b[^?.!]{0,200}\?\s*", re.I)


def strip_lead_question(text: str) -> str:
    """Remove MedQuAD's heading-like opening ("What are the symptoms of X? ...", "Summary : ...")."""
    t = text.strip()
    for _ in range(2):
        t = _LEAD_LABEL.sub("", t)
        t = _LEAD_Q.sub("", t) if _LEAD_Q.match(t) and _LEAD_Q.sub("", t).strip() else t
    return t.strip()


def trim_whole_sentences(text: str, n: int, max_words: int) -> tuple[str, bool]:
    """Up to n sentences and max_words words, cut only at a sentence end (no "..." endings)."""
    sents = [s for s in _SENT.split(text.strip()) if s]
    out, words = [], 0
    for s in sents[:n]:
        w = len(s.split())
        if out and words + w > max_words:
            break
        out.append(s)
        words += w
    return " ".join(out), len(out) < len(sents)


def format_example_qwen3_v2(r: dict, n_sentences: int = 6, max_words: int = 180) -> dict | None:
    """v2 demo format: no echoed opening question, up to six whole sentences, and the demo
    system prompt (the same one the live bridge sends), so training matches what visitors see.
    Returns None for answers that are too short once cleaned, or that are still a single
    over-long sentence (usually a list that would be cut mid-way)."""
    from ..thinking.prompts import demo_system

    key = r["doc_id"] + "|" + r["question"]
    body = strip_lead_question(r["answer"])
    target, trimmed = trim_whole_sentences(body, n_sentences, max_words)
    if len(target.split()) < 12 or len(target.split()) > max_words + 40:
        return None
    return {
        "id": hashlib.sha256(key.encode()).hexdigest()[:16],
        "doc_id": r["doc_id"], "source": r["source"], "qtype": r["qtype"],
        "question": r["question"], "style": "qwen3_nothink", "system": demo_system(False),
        "trimmed": trimmed, "target": target, "reference_answer": r["answer"],
    }


def format_example_qwen3(r: dict, n_sentences: int = 3, max_words: int = 120) -> dict:
    """Final-answer-only example for Qwen3 NON-thinking mode.

    MedQuAD has question/answer pairs but no reasoning traces. Training these in
    thinking format would teach the model to emit empty or invented reasoning,
    so they are formatted for non-thinking mode (enable_thinking=False) and the
    answer is cut to the same three-sentence limit the system prompt asks for.
    """
    key = r["doc_id"] + "|" + r["question"]
    target, trimmed = trim_to_sentences(r["answer"], n_sentences)
    target, cut = trim_to_words(target, max_words)
    return {
        "id": hashlib.sha256(key.encode()).hexdigest()[:16],
        "doc_id": r["doc_id"], "source": r["source"], "qtype": r["qtype"],
        "question": r["question"], "style": "qwen3_nothink", "trimmed": trimmed or cut,
        "target": target, "reference_answer": r["answer"],
    }
