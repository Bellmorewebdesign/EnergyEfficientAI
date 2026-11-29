#!/usr/bin/env python3
"""MediPredict-AI "training" script — router calibration ONLY.

Per the v0.1 specification, NO language model is trained or fine-tuned, and no
model weights are touched. The only learnable parameters in the prototype are
the two tier thresholds of the transparent complexity estimator. This script
fits them by exhaustive grid search on a small, labeled, synthetic calibration
set (data/calibration_prompts.json, disjoint from the evaluation prompts) and
writes them to configs/calibrated_thresholds.json.

Feature weights stay hand-set and visible in configs/default.json.

Usage:
    python scripts/train.py [--config configs/default.json] [--out configs/calibrated_thresholds.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medipredict.complexity import extract_features, score_features, tier_for_score  # noqa: E402
from medipredict.config import load_config, load_json, resolve_path  # noqa: E402

TIER_INDEX = {"low": 0, "medium": 1, "high": 2}


def fit_thresholds(scores: list[float], labels: list[str], step: float = 0.005) -> tuple[dict, float, float]:
    """Grid search over (medium, high) thresholds.

    Objective: maximize accuracy; ties broken by fewer *under*-estimates (an
    under-estimate gives a complex query too small a budget, which is the
    riskier error), then by the widest margin to the nearest calibration score.
    """
    grid = [round(i * step, 4) for i in range(1, int(1 / step))]
    best, best_key = None, None
    for m in grid:
        for h in grid:
            if h <= m:
                continue
            th = {"medium": m, "high": h}
            preds = [tier_for_score(s, th) for s in scores]
            acc = sum(p == y for p, y in zip(preds, labels)) / len(labels)
            under = sum(TIER_INDEX[p] < TIER_INDEX[y] for p, y in zip(preds, labels))
            margin = min(min(abs(s - m), abs(s - h)) for s in scores)
            key = (acc, -under, margin)
            if best_key is None or key > best_key:
                best, best_key = th, key
    return best, best_key[0], best_key[2]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--calibration", default="data/calibration_prompts.json")
    ap.add_argument("--out", default="configs/calibrated_thresholds.json")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)["complexity"]
    items = load_json(args.calibration)["prompts"]
    scores = [score_features(extract_features(it["prompt"], cfg), cfg) for it in items]
    labels = [it["tier"] for it in items]

    thresholds, acc, margin = fit_thresholds(scores, labels)
    print(f"Calibrated thresholds: {thresholds}  (calibration accuracy {acc:.2%}, min margin {margin:.3f})")
    for it, s in zip(items, scores):
        pred = tier_for_score(s, thresholds)
        flag = "" if pred == it["tier"] else "   <-- mismatch"
        print(f"  {s:.3f}  label={it['tier']:<6} pred={pred:<6} {it['prompt'][:60]}{flag}")

    # Diagnostic only: how the fitted thresholds behave on the held-out test set.
    test = load_json("data/test_prompts.json")["prompts"]
    hits = sum(
        tier_for_score(score_features(extract_features(t["prompt"], cfg), cfg), thresholds) == t["expected_tier"]
        for t in test
    )
    print(f"Held-out test-prompt tier agreement: {hits}/{len(test)} (diagnostic, not used for fitting)")

    out = {
        "tier_thresholds": thresholds,
        "calibration_accuracy": round(acc, 4),
        "min_margin": round(margin, 4),
        "n_calibration_prompts": len(items),
        "held_out_tier_agreement": f"{hits}/{len(test)}",
        "note": "Router calibration only. No language-model training or fine-tuning was performed.",
    }
    with open(resolve_path(args.out), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
