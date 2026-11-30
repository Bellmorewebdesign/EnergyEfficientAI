#!/usr/bin/env python3
"""Fit the explainable routing rule on router-development results (both modes run).

    python scripts/qwen3_router_fit.py results/qwen3/base_router_dev --out configs/router_rule.json

Refuses to fit on a run whose question set is a registered hold-out.
Writes the rule plus a fit report (always-quick, always-thinking, oracle,
fitted rule on dev, and leave-one-out cross-validation of the fitting
procedure, which is the more honest estimate for unseen questions).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medipredict.config import resolve_path  # noqa: E402
from medipredict.thinking.benchmark import read_results  # noqa: E402
from medipredict.thinking.router import aggregate_dev, baselines, fit_rule, loocv  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--out", default="configs/router_rule.json")
    ap.add_argument("--tolerance", type=float, default=0.0,
                    help="accepted accuracy loss vs always-thinking (fraction, e.g. 0.02)")
    ap.add_argument("--max-conditions", type=int, default=2)
    args = ap.parse_args(argv)

    run = resolve_path(args.run_dir)
    rows, meta, items = read_results(run)
    if str(meta.get("question_set", "")).startswith("holdout:"):
        print("REFUSED: this run used a protected hold-out set; fit the router on router-dev questions only.")
        return 2
    dev = aggregate_dev(rows, items)
    if len(dev) < 10:
        print(f"Only {len(dev)} dev questions have graded results in both modes; need >= 10.")
        return 1
    base = baselines(dev)
    rule, ev = fit_rule(dev, args.tolerance, args.max_conditions)
    cv = loocv(dev, args.tolerance, args.max_conditions)
    rule.meta.update({
        "status": "fitted on router-development questions",
        "fitted_on": {"run_dir": str(args.run_dir), "run_id": meta.get("run_id"), "model": meta.get("model"),
                      "n_questions": len(dev), "question_set": meta.get("question_set")},
        "tolerance": args.tolerance,
        "dev_performance": ev, "loocv_estimate": cv, "baselines_on_dev": base,
    })
    rule.save(resolve_path(args.out))

    def line(name, d):
        return (f"| {name} | {d['accuracy']:.3f} | {d['wh_per_answer']:.5f} | "
                f"{d.get('s_per_answer', float('nan')):.2f} | {d.get('share_thinking', float('nan')):.2f} |")

    rep = [f"# Router fit on `{meta.get('question_set')}` ({len(dev)} questions, model `{meta.get('model')}`)", "",
           f"Rule: **{rule.describe()}**", "",
           "| strategy | accuracy | Wh / answer | s / answer | share thinking |", "|---|---|---|---|---|",
           line("always quick", base["always_quick"]), line("always thinking", base["always_thinking"]),
           line("fitted rule (in-sample)", ev), line("fitted rule (leave-one-out)", cv),
           f"| oracle (hindsight, not achievable) | {base['oracle_per_question']['accuracy']:.3f} | "
           f"{base['oracle_per_question']['wh_per_answer']:.5f} | | |", "",
           "In-sample numbers are optimistic; the leave-one-out row is the better estimate. "
           "Router energy here is the dev-run energy of the chosen mode; the live router experiment "
           "measures routing overhead directly."]
    (run / "router_fit.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))
    print(f"\nSaved rule to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
