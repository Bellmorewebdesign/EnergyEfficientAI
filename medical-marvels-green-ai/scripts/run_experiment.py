#!/usr/bin/env python3
"""Run the reproducible A–D experiment (or the precision sweep) and write CSVs + report.

Examples:
    python scripts/run_experiment.py                                    # mock model, A–D
    python scripts/run_experiment.py --experiment configs/precision_sweep.json --out results/mock_precision_sweep
    python scripts/run_experiment.py --config configs/hf_qwen05b.json --out results/hf_qwen05b
    python scripts/run_experiment.py --repeats 1 --out results/smoke     # quick smoke run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medipredict.config import load_config, load_json  # noqa: E402
from medipredict.experiment import run_experiment  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--experiment", default="configs/experiment.json")
    ap.add_argument("--out", default="results/mock_A-D")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--prompts", default=None, help="override prompts_file, e.g. data/prepared/medquad/medquad_eval_prompts.json")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    exp = load_json(args.experiment)
    if args.repeats is not None:
        exp["repeats"] = args.repeats
    if args.prompts:
        exp["prompts_file"] = args.prompts
    if args.run_id:
        exp["run_id"] = args.run_id

    res = run_experiment(cfg, exp, args.out)
    print(f"Run {res['run_id']}: {len(res['rows'])} queries -> {res['out_dir']}")
    for c in res["summary"]["by_condition"]:
        print(f"  {c['condition']:<7} energy/query={c['energy_j_per_query_mean']} J [{c['energy_label']}]  "
              f"tokens={c['generated_tokens_total_mean']}  latency={c['latency_s_mean']} s  "
              f"quality={c['quality_mean']}  fallback={c['fallback_rate']}")
    print(f"Report: {res['out_dir']}/report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
