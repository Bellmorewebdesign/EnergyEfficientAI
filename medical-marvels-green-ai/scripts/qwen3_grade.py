#!/usr/bin/env python3
"""Blind human grading for benchmark answers (needed when questions have no answer key).

    python scripts/qwen3_grade.py export results/qwen3/base_holdout_router
    # fill in the "grade" column of grading_sheet.csv with correct / partial / incorrect
    python scripts/qwen3_grade.py import results/qwen3/base_holdout_router

The sheet hides which condition/mode produced each answer and is shuffled.
Identical answers appear once. The key linking sheet rows to answers is kept in
grading_key.csv — don't open it while grading. Import rewrites results.csv,
summary.csv and report.md with human scores (score_method = "human").
Grade one run's sheet, or merge several runs' answers into one sheet with --also.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medipredict.config import resolve_path  # noqa: E402
from medipredict.thinking.benchmark import apply_human_grades, read_results  # noqa: E402
from medipredict.thinking.grading import export_blind_sheet, import_blind_grades  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["export", "import"])
    ap.add_argument("run_dir")
    ap.add_argument("--also", nargs="*", default=[], help="more run dirs: one shared sheet / apply to all")
    ap.add_argument("--sheet", default=None, help="default: <run_dir>/grading_sheet.csv")
    args = ap.parse_args(argv)

    run_dirs = [resolve_path(args.run_dir)] + [resolve_path(d) for d in args.also]
    sheet = Path(args.sheet) if args.sheet else run_dirs[0] / "grading_sheet.csv"
    key = sheet.with_name("grading_key.csv")
    if args.action == "export":
        rows, items = [], {}
        for d in run_dirs:
            r, _, it = read_results(d)
            rows += r
            items.update(it)
        n = export_blind_sheet(rows, items, sheet, key)
        print(f"Wrote {n} distinct answers to {sheet} (key: {key})")
    else:
        grades = import_blind_grades(sheet, key)
        for d in run_dirs:
            print(f"{d}: applied human grades to {apply_human_grades(d, grades)} answers")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
