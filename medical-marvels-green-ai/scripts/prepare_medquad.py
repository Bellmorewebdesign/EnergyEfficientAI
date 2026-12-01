#!/usr/bin/env python3
"""Step 1 — prepare MedQuAD for fine-tuning (runs on the training PC, CPU only).

Get the data once (outside the pipeline):
    git clone https://github.com/abachaa/MedQuAD external/MedQuAD

Then:
    python scripts/prepare_medquad.py --config configs/finetune_qwen05b_medquad.json

Writes to data/prepared/medquad/:
    train.jsonl, val.jsonl, test.jsonl   budget-tagged, trimmed training examples
    medquad_eval_prompts.json            held-out test items for run_experiment.py
    data_card.json                       counts, filters applied, license/attribution
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medipredict.config import load_config, load_json, resolve_path  # noqa: E402
from medipredict.finetune import data as D  # noqa: E402
from medipredict.thinking.questions import Exclusion  # noqa: E402


def prepare(ft: dict, pipeline_cfg: dict) -> dict:
    d = ft["data"]
    seed = int(d.get("seed", 42))
    raw = D.load_medquad(d["source"])
    rows, stats = D.clean_and_filter(raw, int(d["min_question_words"]), int(d["min_answer_words"]))

    eval_qs = [p["prompt"] for p in load_json("data/test_prompts.json")["prompts"]]
    eval_qs += [p["prompt"] for p in load_json("data/calibration_prompts.json")["prompts"]]
    rows, n_overlap = D.drop_eval_overlap(rows, eval_qs, float(d["eval_overlap_jaccard"]))

    # Protected sets: hold-out baselines (checksum-verified) and router-development questions.
    manifests = [resolve_path(m) for m in d.get("exclude_holdouts", []) if resolve_path(m).exists()]
    missing = [m for m in d.get("exclude_holdouts", []) if not resolve_path(m).exists()]
    if missing and d.get("require_holdouts", False):
        raise SystemExit(f"hold-out manifest(s) not found: {missing}. Register the baseline first "
                         "(scripts/register_holdout.py) or set require_holdouts=false for a smoke test.")
    qfiles = [resolve_path(f) for f in d.get("exclude_question_files", []) if resolve_path(f).exists()]
    excl = Exclusion.from_files(manifests, qfiles, float(d["eval_overlap_jaccard"]))
    rows, n_protected = excl.filter(rows)

    splits = D.split_by_document(rows, float(d["val_frac"]), float(d["test_frac"]), seed)
    tiers = pipeline_cfg["budget"]["tier_budgets"]
    out = resolve_path(d["prepared_dir"])
    formatted = {}
    for name, part in splits.items():
        if d.get("format") == "qwen3_nothink_v2":
            ex = (D.format_example_qwen3_v2(r, int(d.get("n_sentences", 6)), int(d.get("max_answer_words", 180)))
                  for r in part)
            formatted[name] = [e for e in ex if e is not None]
        elif d.get("format") == "qwen3_nothink":
            formatted[name] = [D.format_example_qwen3(r, int(d.get("n_sentences", 3)), int(d.get("max_answer_words", 120)))
                               for r in part]
        else:
            formatted[name] = [D.format_example(r, tiers, seed, float(d["budget_mix_prob"])) for r in part]
        D.write_jsonl(out / f"{name}.jsonl", formatted[name])

    eval_prompts = D.to_eval_prompts(splits["test"], int(d["n_eval_prompts"]), seed)
    with open(out / "medquad_eval_prompts.json", "w", encoding="utf-8") as fh:
        json.dump(eval_prompts, fh, indent=2, ensure_ascii=False)

    card = {
        "dataset": "MedQuAD (Ben Abacha & Demner-Fushman, BMC Bioinformatics 2019)",
        "license": "CC BY 4.0 — attribution required; see the MedQuAD repository",
        "contains_patient_data": False,
        "source": d["source"],
        "raw_pairs": len(raw),
        "filter_stats": dict(stats),
        "dropped_eval_overlap": n_overlap,
        "dropped_protected_overlap": n_protected,
        "protected_sets": {"holdouts": [str(m) for m in manifests], "missing_holdouts": missing,
                           "question_files": [str(f) for f in qfiles], "n_protected_questions": len(excl)},
        "format": d.get("format", "budget_hint"),
        "split_sizes": {k: len(v) for k, v in formatted.items()},
        "split_unit": "source document (no document appears in two splits)",
        "budget_distribution_train": dict(Counter(e.get("budget", "n/a") for e in formatted["train"])),
        "trimmed_fraction_train": round(sum(e["trimmed"] for e in formatted["train"]) / max(len(formatted["train"]), 1), 4),
        "qtype_distribution_train": dict(Counter(e["qtype"] for e in formatted["train"]).most_common(20)),
        "n_eval_prompts": len(eval_prompts["prompts"]),
        "seed": seed,
    }
    with open(out / "data_card.json", "w", encoding="utf-8") as fh:
        json.dump(card, fh, indent=2)
    return card


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/finetune_qwen05b_medquad.json")
    ap.add_argument("--pipeline-config", default="configs/default.json", help="source of the tier budgets")
    args = ap.parse_args(argv)
    card = prepare(load_json(args.config), load_config(args.pipeline_config))
    print(json.dumps(card, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
