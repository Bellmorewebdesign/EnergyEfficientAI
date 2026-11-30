#!/usr/bin/env python3
"""Compare two benchmark runs mode by mode, e.g. base qwen3:8b vs the fine-tuned model.

    python scripts/qwen3_compare.py results/qwen3/base_reasoning_check results/qwen3/ft_reasoning_check

Flags a possible loss of reasoning ability when, in thinking mode, accuracy drops
by more than --max-drop, thinking stops appearing, or truncation rises. Both runs
must use the same question set. Energy labels must match to compare energy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medipredict.config import resolve_path  # noqa: E402
from medipredict.thinking.benchmark import read_results, summarize  # noqa: E402

KEYS = ["accuracy", "energy_wh_mean", "total_s_mean", "ttfa_s_mean", "output_tokens_mean",
        "thinking_observed_rate", "truncated_rate", "missing_rate", "over_3_sentences_rate"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--max-drop", type=float, default=0.05, help="tolerated accuracy drop (fraction)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    rb, mb, _ = read_results(resolve_path(args.before))
    ra, ma, _ = read_results(resolve_path(args.after))
    if mb["question_set"] != ma["question_set"]:
        print(f"WARNING: different question sets: {mb['question_set']} vs {ma['question_set']}")
    sb = {s["condition"]: s for s in summarize(rb)}
    sa = {s["condition"]: s for s in summarize(ra)}
    lines = [f"# {mb['model']} → {ma['model']} on `{mb['question_set']}`", "",
             "| condition | metric | before | after |", "|---|---|---|---|"]
    warnings = []
    for cond in [c for c in ("quick", "thinking", "auto") if c in sb and c in sa]:
        for k in KEYS:
            lines.append(f"| {cond} | {k} | {sb[cond][k]} | {sa[cond][k]} |")
        b_acc, a_acc = sb[cond]["accuracy"], sa[cond]["accuracy"]
        if b_acc is not None and a_acc is not None and a_acc < b_acc - args.max_drop:
            warnings.append(f"{cond}: accuracy fell {b_acc:.3f} → {a_acc:.3f}")
        if sb[cond]["energy_label"] != sa[cond]["energy_label"]:
            warnings.append(f"{cond}: energy labels differ ({sb[cond]['energy_label']} vs {sa[cond]['energy_label']})")
    t_b, t_a = sb.get("thinking"), sa.get("thinking")
    if t_b and t_a:
        if (t_a["thinking_observed_rate"] or 0) < (t_b["thinking_observed_rate"] or 0) - 0.1:
            warnings.append("thinking mode: reasoning appears less often after tuning")
        if (t_a["truncated_rate"] or 0) > (t_b["truncated_rate"] or 0) + 0.05:
            warnings.append("thinking mode: more truncated answers after tuning")
    q_a = sa.get("quick")
    if q_a and (q_a["thinking_observed_rate"] or 0) > 0:
        warnings.append("quick mode: reasoning observed despite think=false after tuning")
    if "thinking" in sb and sb["thinking"]["accuracy"] is None:
        warnings.append("thinking-mode accuracy not graded: cannot assess reasoning loss yet")
    lines += ["", "## Warnings", ""] + ([f"* {w}" for w in warnings] or ["* None."])
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    return 1 if warnings else 0


if __name__ == "__main__":
    raise SystemExit(main())
