#!/usr/bin/env python3
"""Compare Direct and Thinking reasoning modes on the same model, adapter and question.

    python scripts/compare_modes.py --config runs/qwen3-smoke/infer-smoke.json --precision int4 \
        --question "Which organ produces insulin? Answer in one sentence." --repeats 3

What it does
* Loads the model once (load time is not counted), then runs one warm-up answer that is
  thrown away, so the first measured run doesn't include CUDA start-up.
* Runs each question in both modes, alternating which mode goes first on each repeat.
* Checks the template: Direct must close an empty thinking block in the prompt, and a
  Direct answer must contain no thinking block.
* Saves everything to results/mode_compare/<timestamp>/ for the paper:
    results.csv          one row per run (tokens, latency, GPU energy, answer)
    summary.json         medians per mode and Thinking / Direct ratios
    run_metadata.json    model, adapter, precision, GPU, library versions, config
    prompts.txt          the exact prompt text each mode sent to the model
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import platform
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from medipredict.config import load_config  # noqa: E402
from medipredict.pipeline import Pipeline  # noqa: E402

MODES = ("direct", "thinking")


def row_for(question, requested, rep, res):
    m, a = res.measurement, res.final_attempt
    thinking_tokens = sum(x.thinking_tokens for x in res.attempts)
    return {
        "question": question,
        "repeat": rep,
        "requested_mode": requested,
        "mode_ran": res.reasoning_mode,
        "generated_tokens": res.total_generated_tokens,
        "thinking_tokens": thinking_tokens,
        "answer_tokens": sum(x.answer_tokens for x in res.attempts),
        "finish_reason": a.finish_reason if a else "",
        "attempts": len(res.attempts),
        "latency_s": round(m.latency_s, 4),
        "gpu_energy_j": None if m.energy_j is None else round(m.energy_j, 3),
        "gpu_energy_wh": None if m.energy_j is None else round(m.energy_j / 3600, 5),
        "energy_label": m.energy_label,
        "energy_method": m.energy_method,
        "thinking_block_in_answer": "<think>" in (a.raw_text if a else "") or "</think>" in (a.raw_text if a else ""),
        "answer": res.model_answer,
    }


def median(rows, key):
    vals = [r[key] for r in rows if r[key] is not None]
    return round(statistics.median(vals), 5) if vals else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--precision", default=None)
    ap.add_argument("--question", action="append", default=[])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    questions = args.question or ["Which organ produces insulin? Answer in one sentence."]

    cfg = load_config(args.config)
    pipe = Pipeline(cfg)
    precision = args.precision or cfg["precision"]["standard"]
    model = pipe.model
    supports = getattr(model, "supports_reasoning_modes", lambda: False)()
    if not supports:
        print("WARNING: this model's chat template has no enable_thinking switch; both modes will run the same way.")

    out = Path(args.out) if args.out else ROOT / "results" / "mode_compare" / dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)

    # Template check: the exact prompt each mode produces.
    checks = {}
    with open(out / "prompts.txt", "w") as f:
        for mode in MODES:
            text = model.render_prompt(questions[0], cfg["budget"]["fixed_budget"], mode) if hasattr(model, "render_prompt") else "(not available)"
            f.write(f"===== {mode} =====\n{text}\n\n")
            checks[mode] = text
    checks_ok = {
        "direct_prompt_closes_empty_think_block": "<think>\n\n</think>" in checks["direct"],
        "thinking_prompt_leaves_thinking_open": "</think>" not in checks["thinking"].split("assistant")[-1],
    }

    pipe.model.set_precision(precision)
    print("warm-up run (not recorded)...", flush=True)
    pipe.run(questions[0], "fixed", precision, False, "direct")

    rows = []
    for rep in range(args.repeats):
        order = MODES if rep % 2 == 0 else tuple(reversed(MODES))
        for q in questions:
            for mode in order:
                res = pipe.run(q, "fixed", precision, False, mode)
                r = row_for(q, mode, rep, res)
                rows.append(r)
                print(f"[{rep}] {mode:8s} ran={r['mode_ran']:8s} tokens={r['generated_tokens']:4d} "
                      f"(thinking {r['thinking_tokens']}) {r['latency_s']:.2f} s  "
                      f"{r['gpu_energy_wh']} Wh [{r['energy_label']}]  finish={r['finish_reason']}", flush=True)

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {"questions": questions, "repeats": args.repeats, "precision": precision, "template_checks": checks_ok, "modes": {}}
    for mode in MODES:
        mr = [r for r in rows if r["requested_mode"] == mode]
        summary["modes"][mode] = {
            "runs": len(mr),
            "all_ran_requested_mode": all(r["mode_ran"] == mode for r in mr),
            "median_generated_tokens": median(mr, "generated_tokens"),
            "median_thinking_tokens": median(mr, "thinking_tokens"),
            "median_answer_tokens": median(mr, "answer_tokens"),
            "median_latency_s": median(mr, "latency_s"),
            "median_gpu_energy_wh": median(mr, "gpu_energy_wh"),
            "runs_cut_off_by_length": sum(r["finish_reason"] == "length" for r in mr),
        }
    d, t = summary["modes"]["direct"], summary["modes"]["thinking"]
    ratio = lambda k: round(t[k] / d[k], 2) if d.get(k) and t.get(k) else None
    summary["thinking_over_direct"] = {k: ratio(k) for k in ("median_generated_tokens", "median_latency_s", "median_gpu_energy_wh")}
    summary["direct_has_no_thinking"] = all(
        r["thinking_tokens"] == 0 and not r["thinking_block_in_answer"] for r in rows if r["requested_mode"] == "direct")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    meta = {"date": dt.datetime.now().astimezone().isoformat(), "config_file": args.config, "config": cfg,
            "model": model.describe(), "python": platform.python_version()}
    try:
        import peft
        import torch
        import transformers
        meta["versions"] = {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}
    except Exception:
        pass
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    print("\n" + json.dumps({k: summary[k] for k in ("template_checks", "direct_has_no_thinking", "modes", "thinking_over_direct")}, indent=2))
    print(f"\nSaved to {out}")
    return 0 if summary["direct_has_no_thinking"] and summary["modes"]["direct"]["all_ran_requested_mode"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
