#!/usr/bin/env python3
"""Build router-development and reasoning-check question sets (never the hold-out).

    python scripts/prepare_router_dev.py --holdout data/holdout/qwen25_7b_baseline/manifest.json

Sources
  * MedMCQA validation split (openlifescienceai/medmcqa, Apache-2.0): medical
    entrance-exam multiple-choice questions with an answer key, so accuracy is
    graded automatically. Needs the `datasets` package and a one-time download.
    Only single-answer items with 4 options and no images are used.
  * data/test_prompts.json: the 22 synthetic open questions with key facts
    (graded by key-fact recall; crude).

Writes
  data/router_dev/router_dev.json        – for fitting the routing rule
  data/router_dev/reasoning_check.json   – separate MCQs to check both modes
                                           before vs after fine-tuning
Any question matching the hold-out (exact or token-Jaccard >= 0.6) is dropped,
and the two output sets are disjoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medipredict.config import load_json, resolve_path  # noqa: E402
from medipredict.thinking.questions import Exclusion, fingerprint  # noqa: E402


def medmcqa_items(split: str, limit_scan: int | None) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("openlifescienceai/medmcqa", split=split)
    out = []
    for i, r in enumerate(ds):
        if limit_scan and i >= limit_scan:
            break
        if r.get("choice_type") != "single":
            continue
        opts = [r.get(k) for k in ("opa", "opb", "opc", "opd")]
        q = (r.get("question") or "").strip()
        if not q or any(not o for o in opts) or "image" in q.lower() or "figure" in q.lower():
            continue
        out.append({"id": f"MCQ-{r.get('id', i)}", "question": q, "choices": [str(o).strip() for o in opts],
                    "answer_letter": "ABCD"[int(r["cop"])], "category": r.get("subject_name") or "unknown"})
    return out


def stratified_pick(items: list[dict], n: int, seed: int) -> list[dict]:
    """Deterministic, roughly subject-balanced sample."""
    def key(it):
        return hashlib.sha256(f"{seed}:{it['id']}".encode()).hexdigest()

    by: dict = {}
    for it in sorted(items, key=key):
        by.setdefault(it.get("category", ""), []).append(it)
    picked, cats = [], sorted(by)
    while len(picked) < n and any(by.values()):
        for c in cats:
            if by[c] and len(picked) < n:
                picked.append(by[c].pop(0))
    return picked


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdout", action="append", default=[], help="hold-out manifest(s) to exclude")
    ap.add_argument("--n-dev-mcq", type=int, default=60)
    ap.add_argument("--n-check-mcq", type=int, default=40)
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--medmcqa-split", default="validation")
    ap.add_argument("--scan", type=int, default=20000, help="scan only the first N MedMCQA rows")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out-dir", default="data/router_dev")
    args = ap.parse_args(argv)

    excl = Exclusion.from_files(manifests=[resolve_path(m) for m in args.holdout])
    if not args.holdout:
        print("WARNING: no --holdout given; the baseline questions are NOT being excluded.")
    pool, dropped = excl.filter(medmcqa_items(args.medmcqa_split, args.scan))
    picked = stratified_pick(pool, args.n_dev_mcq + args.n_check_mcq, args.seed)
    dev_mcq, check = picked[: args.n_dev_mcq], picked[args.n_dev_mcq:]

    dev = list(dev_mcq)
    if not args.no_synthetic:
        syn = [{"id": p["id"], "question": p["prompt"], "key_facts": p["key_facts"], "category": p["category"]}
               for p in load_json("data/test_prompts.json")["prompts"]]
        syn, d2 = excl.filter(syn)
        dropped += d2
        dev += syn
    assert not ({fingerprint(i["question"]) for i in dev} & {fingerprint(i["question"]) for i in check})

    out = resolve_path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    note = "Router development only. Never used for training evaluation claims on the hold-out."
    (out / "router_dev.json").write_text(json.dumps({"_comment": note, "questions": dev}, indent=2, ensure_ascii=False))
    (out / "reasoning_check.json").write_text(json.dumps(
        {"_comment": "Separate MCQs to compare both modes before vs after fine-tuning.", "questions": check},
        indent=2, ensure_ascii=False))
    card = {"router_dev": len(dev), "router_dev_mcq": len(dev_mcq), "reasoning_check": len(check),
            "dropped_for_holdout_overlap": dropped, "holdout_manifests": args.holdout,
            "subjects_dev": dict(Counter(i.get("category") for i in dev_mcq)),
            "sources": {"MedMCQA": "openlifescienceai/medmcqa (Apache-2.0)", "synthetic": "data/test_prompts.json"}}
    (out / "data_card.json").write_text(json.dumps(card, indent=2))
    print(json.dumps(card, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
