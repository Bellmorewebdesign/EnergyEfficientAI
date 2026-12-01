#!/usr/bin/env python3
"""Run Qwen3 quick / thinking / auto conditions through local Ollama and record results.

Pre-training evaluation on the protected baseline questions (both modes):
    python scripts/qwen3_benchmark.py --holdout data/holdout/qwen25_7b_baseline/manifest.json \
        --conditions quick,thinking --out results/qwen3/base_holdout_modes

Router development data (separate questions; both modes):
    python scripts/qwen3_benchmark.py --questions data/router_dev/router_dev.json \
        --conditions quick,thinking --out results/qwen3/base_router_dev

Router experiment (same weights, three strategies, routing overhead included):
    python scripts/qwen3_benchmark.py --holdout data/holdout/qwen25_7b_baseline/manifest.json \
        --conditions quick,thinking,auto --out results/qwen3/base_holdout_router

Fine-tuned model: add --model medipredict-qwen3-8b-medquad (the original qwen3:8b stays untouched).

Output: results.csv (visible answers only, never reasoning), summary.csv, report.md,
run_metadata.json, questions_used.json. Prompts and answers stay on this machine:
the only network traffic is to the local Ollama server.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medipredict.config import load_json, resolve_path  # noqa: E402
from medipredict.thinking.benchmark import run_benchmark  # noqa: E402
from medipredict.thinking.questions import load_questions, verify_holdout  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--holdout", help="manifest.json of a registered hold-out set (checksum verified)")
    src.add_argument("--questions", help="question file (.json/.jsonl/.csv/.txt)")
    ap.add_argument("--config", default="configs/qwen3_benchmark.json")
    ap.add_argument("--conditions", default="quick,thinking", help="comma list of quick,thinking,auto")
    ap.add_argument("--model", default=None, help="Ollama model name (default from config: qwen3:8b)")
    ap.add_argument("--router-rule", default=None)
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N questions only (smoke tests)")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    cfg = load_json(args.config)
    for k, v in (("model", args.model), ("router_rule", args.router_rule), ("repeats", args.repeats), ("run_id", args.run_id)):
        if v is not None:
            cfg[k] = v
    if args.holdout:
        items, qset = verify_holdout(resolve_path(args.holdout)), f"holdout:{Path(args.holdout).parent.name}"
    else:
        items, qset = load_questions(resolve_path(args.questions)), Path(args.questions).name
    if args.limit:
        items = items[: args.limit]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    bad = set(conditions) - {"quick", "thinking", "auto"}
    if bad:
        ap.error(f"unknown conditions: {bad}")
    if cfg.get("router_rule"):
        cfg["router_rule"] = str(resolve_path(cfg["router_rule"]))
    out = resolve_path(args.out)
    run_benchmark(cfg, items, qset, conditions, out)
    print((out / "report.md").read_text().split("## Thinking used")[0])
    print(f"Wrote {out}/results.csv, summary.csv, report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
