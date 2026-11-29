#!/usr/bin/env python3
"""Compare two experiment runs condition-by-condition (e.g. base vs fine-tuned model).

    python scripts/compare_runs.py results/gpu_base_medquad results/gpu_ft_medquad --out results/base_vs_ft_medquad.csv

Optionally amortize the one-off training energy against per-query savings:
    ... --training-summary runs/qwen05b-medquad-lora/training_summary.json

Both runs must use the same prompts file and conditions. Energy labels are
carried through; comparing "measured" with "estimated" values is flagged.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

METRICS = ["energy_j_per_query_mean", "generated_tokens_total_mean", "latency_s_mean", "quality_mean", "fallback_rate"]


def _read(d: Path) -> dict:
    with open(d / "summary.csv", newline="", encoding="utf-8") as fh:
        return {r["condition"]: r for r in csv.DictReader(fh)}


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a", help="reference run dir (e.g. base model)")
    ap.add_argument("run_b", help="comparison run dir (e.g. fine-tuned model)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--training-summary", default=None)
    args = ap.parse_args(argv)

    a, b = _read(Path(args.run_a)), _read(Path(args.run_b))
    rows = []
    for cond in a:
        if cond not in b:
            continue
        row = {"condition": cond, "energy_label_a": a[cond]["energy_label"], "energy_label_b": b[cond]["energy_label"]}
        for m in METRICS:
            va, vb = _f(a[cond].get(m)), _f(b[cond].get(m))
            row[f"{m}_a"], row[f"{m}_b"] = va, vb
            row[f"{m}_rel_change_pct"] = round(100 * (vb - va) / va, 2) if va not in (None, 0) and vb is not None else None
        row["labels_comparable"] = row["energy_label_a"] == row["energy_label_b"]
        rows.append(row)

    if args.training_summary:
        te = json.load(open(args.training_summary))["training_energy"]
        for row in rows:
            ea, eb = row["energy_j_per_query_mean_a"], row["energy_j_per_query_mean_b"]
            saving = None if ea is None or eb is None else ea - eb
            row["training_energy_j"] = te["energy_j"]
            row["training_energy_label"] = te["energy_label"]
            row["break_even_queries"] = (round(te["energy_j"] / saving) if saving and saving > 0 and te["energy_j"] else
                                         "never (no per-query saving)")

    for r in rows:
        print(f"{r['condition']}: energy {r['energy_j_per_query_mean_rel_change_pct']}%  tokens "
              f"{r['generated_tokens_total_mean_rel_change_pct']}%  quality {r['quality_mean_a']} -> {r['quality_mean_b']}"
              + ("" if r["labels_comparable"] else "  [WARNING: energy labels differ]")
              + (f"  break-even: {r['break_even_queries']}" if "break_even_queries" in r else ""))
    if args.out and rows:
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
