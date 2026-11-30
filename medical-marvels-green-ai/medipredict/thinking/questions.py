"""Question files, fingerprints and protected hold-out sets.

A hold-out set (e.g. the 20-question Qwen2.5-7B baseline) is registered once:
its file is copied byte-for-byte, checksummed, and its questions fingerprinted.
Training-data preparation and router development then refuse any question that
matches a hold-out question exactly (after normalization) or nearly (token
Jaccard >= threshold). Evaluation runs verify the checksum before using it.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

_TOK = re.compile(r"[a-z0-9]+")
QUESTION_KEYS = ("question", "prompt", "q", "query", "input")
ID_KEYS = ("id", "qid", "question_id")
ANSWER_LETTER_KEYS = ("answer_letter", "correct_letter", "cop", "answer_idx")


class HoldoutViolation(RuntimeError):
    pass


def normalize(q: str) -> str:
    return " ".join(_TOK.findall((q or "").lower()))


def fingerprint(q: str) -> str:
    return hashlib.sha256(normalize(q).encode()).hexdigest()[:16]


def token_set(q: str) -> set:
    return set(_TOK.findall((q or "").lower()))


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- loading
def _raw_records(path: Path) -> list:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with open(path, newline="", encoding="utf-8-sig") as fh:
            return list(csv.DictReader(fh))
    if suffix == ".jsonl":
        with open(path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    if suffix == ".txt":
        with open(path, encoding="utf-8") as fh:
            return [line.strip() for line in fh if line.strip()]
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        for key in ("questions", "prompts", "items", "data"):
            if isinstance(data.get(key), list):
                return data[key]
        raise ValueError(f"{path}: no list under questions/prompts/items/data")
    return data


def _first(d: dict, keys) -> object:
    lower = {k.lower(): k for k in d}
    for k in keys:
        if k in lower and d[lower[k]] not in (None, ""):
            return d[lower[k]]
    return None


def _parse_json_field(v):
    if isinstance(v, str) and v.strip().startswith(("[", "{")):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return v
    return v


def load_questions(path: str | Path, id_prefix: str = "Q") -> list[dict]:
    """Load questions from .json/.jsonl/.csv/.txt. Field names are auto-detected.

    Each item: {id, question, [choices, answer_letter, key_facts, reference_answer,
    category], extra}. Unrecognized fields are kept untouched under ``extra``.
    """
    path = Path(path)
    items = []
    for i, rec in enumerate(_raw_records(path), 1):
        if isinstance(rec, str):
            rec = {"question": rec}
        q = _first(rec, QUESTION_KEYS)
        if not q:
            raise ValueError(f"{path}: record {i} has no question field ({QUESTION_KEYS})")
        item = {"id": str(_first(rec, ID_KEYS) or f"{id_prefix}{i:03d}"), "question": str(q).strip()}
        choices = _parse_json_field(_first(rec, ("choices", "options")))
        if isinstance(choices, list) and choices:
            item["choices"] = [str(c) for c in choices]
            letter = _first(rec, ANSWER_LETTER_KEYS)
            if letter is not None:
                item["answer_letter"] = _to_letter(letter)
        kf = _parse_json_field(_first(rec, ("key_facts",)))
        if isinstance(kf, list) and kf:
            item["key_facts"] = [f if isinstance(f, list) else [f] for f in kf]
        ref = _first(rec, ("reference_answer", "reference", "gold_answer", "expected_answer"))
        if ref:
            item["reference_answer"] = str(ref)
        cat = _first(rec, ("category", "subject", "topic"))
        if cat:
            item["category"] = str(cat)
        used = set(QUESTION_KEYS) | set(ID_KEYS) | set(ANSWER_LETTER_KEYS) | {
            "choices", "options", "key_facts", "reference_answer", "reference", "gold_answer",
            "expected_answer", "category", "subject", "topic"}
        item["extra"] = {k: v for k, v in rec.items() if k.lower() not in used}
        items.append(item)
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate question ids")
    return items


def _to_letter(v) -> str:
    s = str(v).strip()
    if s.isdigit():  # 0- or 1-based index; MedMCQA 'cop' is 0-based
        return "ABCDEFGH"[int(s)]
    return s[:1].upper()


# --------------------------------------------------------------------------- hold-out sets
def register_holdout(source: str | Path, dest_dir: str | Path, name: str, overwrite: bool = False) -> dict:
    """Copy a baseline question file unchanged and write a fingerprint manifest."""
    source, dest_dir = Path(source), Path(dest_dir)
    items = load_questions(source)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / source.name
    src_hash = file_sha256(source)
    manifest_path = dest_dir / "manifest.json"
    if manifest_path.exists() and not overwrite:
        old = json.loads(manifest_path.read_text())
        if old["sha256"] != src_hash:
            raise HoldoutViolation(f"{manifest_path} already registers a DIFFERENT file; refusing to overwrite")
        return old
    shutil.copy2(source, dest)
    manifest = {
        "name": name,
        "file": dest.name,
        "sha256": src_hash,
        "n_questions": len(items),
        "ids": [it["id"] for it in items],
        "fingerprints": [fingerprint(it["question"]) for it in items],
        "purpose": "Protected evaluation set. Never used for training or router development.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def verify_holdout(manifest_path: str | Path) -> list[dict]:
    """Check the registered file is byte-identical, then return its questions."""
    manifest_path = Path(manifest_path)
    m = json.loads(manifest_path.read_text())
    f = manifest_path.parent / m["file"]
    if file_sha256(f) != m["sha256"]:
        raise HoldoutViolation(f"{f} has changed since registration (checksum mismatch)")
    return load_questions(f)


class Exclusion:
    """Questions that must not appear in training or router-development data."""

    def __init__(self, questions: list[str], jaccard: float = 0.6):
        self.fps = {fingerprint(q) for q in questions}
        self.sets = [token_set(q) for q in questions]
        self.jaccard = jaccard

    @classmethod
    def from_files(cls, manifests: list[str | Path] = (), question_files: list[str | Path] = (), jaccard: float = 0.6):
        qs = []
        for m in manifests:
            qs += [it["question"] for it in verify_holdout(m)]
        for f in question_files:
            qs += [it["question"] for it in load_questions(f)]
        return cls(qs, jaccard)

    def __len__(self):
        return len(self.fps)

    def blocks(self, q: str) -> bool:
        if fingerprint(q) in self.fps:
            return True
        t = token_set(q)
        return any(t and s and len(t & s) / len(t | s) >= self.jaccard for s in self.sets)

    def filter(self, items: list[dict], key: str = "question") -> tuple[list[dict], int]:
        kept = [it for it in items if not self.blocks(it[key])]
        return kept, len(items) - len(kept)
