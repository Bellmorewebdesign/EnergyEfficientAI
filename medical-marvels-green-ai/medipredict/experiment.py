"""Reproducible local experiment: conditions A–D over the fixed test-prompt set.

Design choices for fair comparison:
  * conditions are interleaved per (repeat, prompt) in a seeded random order,
    so thermal / background drift does not systematically favour one condition;
  * a warm-up pass (not recorded) runs every condition once before measuring;
  * comparisons vs. baseline A use a paired bootstrap over (repeat, prompt)
    pairs, and a change is only called an improvement if its 95% CI excludes 0.
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import platform
import random
import statistics
import sys
from pathlib import Path

import numpy as np

from . import DISCLAIMER, __version__
from .config import load_json, resolve_path
from .evaluation import score_item
from .pipeline import Pipeline, QueryResult

RESULT_FIELDS = [
    "run_id", "condition", "condition_label", "repeat", "order_index", "prompt_id", "category",
    "model", "budget_mode", "precision_requested", "precision_used", "precision_supported",
    "verification_enabled", "complexity_score", "complexity_tier", "near_threshold",
    "risk_level", "risk_uncertain", "risk_rules", "expected_risk", "risk_correct",
    "budget_tokens", "budget_tier", "conservative", "verification_required",
    "mode", "mode_reason", "thinking_tokens", "think_content",
    "attempts", "outcome", "verification_passed", "verification_failures",
    "prompt_tokens", "generated_tokens_final", "generated_tokens_total", "finish_reason",
    "latency_s", "cpu_time_s", "energy_j", "energy_label", "energy_method",
    "peak_traced_mem_bytes", "rss_bytes", "weights_bytes", "quality_score", "quality_metric",
]


def environment_info(pipeline: Pipeline) -> dict:
    import os

    return {
        "medipredict_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "model": pipeline.model.describe(),
        "measurement_capabilities": pipeline.meter.capabilities(),
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }


def _row(run_id, cond, repeat, order_idx, item, res: QueryResult, pipeline: Pipeline) -> dict:
    last = res.final_attempt
    quality, metric = score_item(res.model_answer, item)
    ver = last.verification if last else None
    m = res.measurement
    return {
        "run_id": run_id,
        "condition": cond["id"],
        "condition_label": cond["label"],
        "repeat": repeat,
        "order_index": order_idx,
        "prompt_id": item["id"],
        "category": item["category"],
        "model": pipeline.model.name,
        "budget_mode": cond["budget_mode"],
        "precision_requested": res.precision.requested,
        "precision_used": res.precision.used,
        "precision_supported": res.precision.supported,
        "verification_enabled": cond["verification"],
        "complexity_score": res.complexity.score,
        "complexity_tier": res.complexity.tier,
        "near_threshold": res.complexity.near_threshold,
        "risk_level": res.risk.level.value,
        "risk_uncertain": res.risk.uncertain,
        "risk_rules": "|".join(res.risk.matched_rules),
        "expected_risk": item.get("expected_risk") or "",
        "risk_correct": _risk_correct(item, res),
        "mode": res.mode,
        "mode_reason": res.mode_reason,
        "thinking_tokens": last.thinking_tokens if last else 0,
        "think_content": last.think_content if last else False,
        "budget_tokens": res.budget.max_new_tokens,
        "budget_tier": res.budget.tier_used,
        "conservative": res.budget.conservative,
        "verification_required": res.budget.require_verification,
        "attempts": len(res.attempts),
        "outcome": res.outcome,
        "verification_passed": "" if ver is None else ver.passed,
        "verification_failures": "" if ver is None else "|".join(ver.failures),
        "prompt_tokens": last.prompt_tokens if last else 0,
        "generated_tokens_final": last.generated_tokens if last else 0,
        "generated_tokens_total": res.total_generated_tokens,
        "finish_reason": last.finish_reason if last else "",
        "latency_s": round(m.latency_s, 6),
        "cpu_time_s": round(m.cpu_time_s, 6),
        "energy_j": "" if m.energy_j is None else round(m.energy_j, 6),
        "energy_label": m.energy_label,
        "energy_method": m.energy_method,
        "peak_traced_mem_bytes": m.peak_traced_mem_bytes,
        "rss_bytes": m.rss_bytes,
        "weights_bytes": pipeline.model.weights_bytes(),
        "quality_score": round(quality, 4),
        "quality_metric": metric,
    }


def _risk_correct(item: dict, res: QueryResult) -> bool:
    exp = item.get("expected_risk")  # "low" | "moderate" | "high" | "uncertain" | None
    if exp is None:
        return ""  # unlabeled (e.g. MedQuAD items)
    if exp == "uncertain":
        return res.risk.uncertain
    return res.risk.level.value == exp


def run_experiment(cfg: dict, exp_cfg: dict, out_dir: str | Path, pipeline: Pipeline | None = None) -> dict:
    out = resolve_path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pipeline = pipeline or Pipeline(cfg)
    prompts = load_json(exp_cfg["prompts_file"])["prompts"]
    conditions = exp_cfg["conditions"]
    repeats = int(exp_cfg["repeats"])
    rng = random.Random(int(exp_cfg["seed"]))
    run_id = exp_cfg.get("run_id") or _dt.datetime.now().strftime("%Y%m%d-%H%M%S")

    def run_one(cond, item):
        return pipeline.run(item["prompt"], cond["budget_mode"], cond["precision"], cond["verification"])

    for cond in conditions:  # warm-up (not recorded)
        run_one(cond, prompts[0])

    rows, log_path = [], out / "experiment_log.jsonl"
    order_idx = 0
    with open(log_path, "w", encoding="utf-8") as log:
        for repeat in range(repeats):
            for item in prompts:
                order = list(conditions)
                rng.shuffle(order)
                for cond in order:
                    res = run_one(cond, item)
                    row = _row(run_id, cond, repeat, order_idx, item, res, pipeline)
                    rows.append(row)
                    log.write(json.dumps({"row": row, "detail": res.to_dict()}, default=str) + "\n")
                    order_idx += 1

    _write_csv(out / "results.csv", rows, RESULT_FIELDS)
    summary = summarize(rows, conditions, int(exp_cfg["seed"]), int(exp_cfg.get("bootstrap_samples", 2000)))
    _write_csv(out / "summary.csv", summary["by_condition"], list(summary["by_condition"][0].keys()))
    _write_csv(out / "summary_by_category.csv", summary["by_category"], list(summary["by_category"][0].keys()))
    _write_csv(out / "comparisons_vs_A.csv", summary["comparisons"], list(summary["comparisons"][0].keys()))
    env = environment_info(pipeline)
    with open(out / "run_metadata.json", "w", encoding="utf-8") as fh:
        json.dump({"run_id": run_id, "environment": env, "config": cfg, "experiment": exp_cfg}, fh, indent=2, default=str)
    from .report import write_report

    write_report(out / "report.md", summary, env, exp_cfg, rows)
    return {"run_id": run_id, "out_dir": str(out), "rows": rows, "summary": summary, "environment": env}


# ---------------------------------------------------------------------------
def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _f(v):
    return None if v == "" or v is None else float(v)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def _agg(rows: list[dict]) -> dict:
    lat = [r["latency_s"] for r in rows]
    labels = sorted({r["energy_label"] for r in rows})
    return {
        "n_queries": len(rows),
        "energy_label": "+".join(labels),
        "energy_j_per_query_mean": _r(_mean([_f(r["energy_j"]) for r in rows])),
        "energy_j_per_query_std": _r(_std([_f(r["energy_j"]) for r in rows])),
        "generated_tokens_total_mean": _r(_mean([r["generated_tokens_total"] for r in rows])),
        "latency_s_mean": _r(_mean(lat)),
        "latency_s_p50": _r(statistics.median(lat)),
        "cpu_time_s_mean": _r(_mean([r["cpu_time_s"] for r in rows])),
        "quality_mean": _r(_mean([r["quality_score"] for r in rows])),
        "weights_bytes": rows[0]["weights_bytes"] if len({r["weights_bytes"] for r in rows}) == 1 else "varies",
        "peak_traced_mem_bytes_mean": _r(_mean([r["peak_traced_mem_bytes"] for r in rows])),
        "verification_rate": _r(_mean([1.0 if r["verification_required"] else 0.0 for r in rows])),
        "verification_pass_rate": _r(_mean([1.0 if r["verification_passed"] is True else 0.0 for r in rows if r["verification_required"]])),
        "retry_rate": _r(_mean([1.0 if r["attempts"] > 1 else 0.0 for r in rows])),
        "fallback_rate": _r(_mean([1.0 if r["outcome"] == "fallback_safe_message" else 0.0 for r in rows])),
        "risk_classifier_accuracy": _r(_mean([1.0 if r["risk_correct"] else 0.0 for r in rows if r["risk_correct"] != ""])),
        "quality_metric": "+".join(sorted({r["quality_metric"] for r in rows})),
    }


def _std(xs):
    xs = [x for x in xs if x is not None]
    return statistics.stdev(xs) if len(xs) > 1 else None


def _r(v, n=6):
    return None if v is None else round(v, n)


def _paired_bootstrap(a: list[float], b: list[float], seed: int, n: int):
    """Mean of (b - a) and a 95% percentile CI, resampling paired items."""
    diff = np.asarray(b, float) - np.asarray(a, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), (n, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(rows: list[dict], conditions: list[dict], seed: int, n_boot: int) -> dict:
    by_cond = []
    for c in conditions:
        rs = [r for r in rows if r["condition"] == c["id"]]
        by_cond.append({"condition": c["id"], "label": c["label"], **_agg(rs)})

    by_cat = []
    for c in conditions:
        for cat in sorted({r["category"] for r in rows}):
            rs = [r for r in rows if r["condition"] == c["id"] and r["category"] == cat]
            if rs:
                a = _agg(rs)
                by_cat.append({"condition": c["id"], "category": cat, **{k: a[k] for k in (
                    "n_queries", "energy_j_per_query_mean", "generated_tokens_total_mean",
                    "latency_s_mean", "quality_mean", "fallback_rate")}})

    base_id = conditions[0]["id"]
    key = lambda r: (r["repeat"], r["prompt_id"])  # noqa: E731
    base = {key(r): r for r in rows if r["condition"] == base_id}
    metrics = {
        "energy_j": lambda r: _f(r["energy_j"]),
        "generated_tokens_total": lambda r: r["generated_tokens_total"],
        "latency_s": lambda r: r["latency_s"],
        "quality_score": lambda r: r["quality_score"],
        "weights_bytes": lambda r: r["weights_bytes"],
    }
    comps = []
    for c in conditions[1:]:
        other = {key(r): r for r in rows if r["condition"] == c["id"]}
        keys = sorted(set(base) & set(other))
        for name, get in metrics.items():
            a = [get(base[k]) for k in keys]
            b = [get(other[k]) for k in keys]
            if any(v is None for v in a + b):
                comps.append({"condition": c["id"], "vs": base_id, "metric": name, "baseline_mean": None,
                              "condition_mean": None, "diff_mean": None, "rel_change_pct": None,
                              "ci95_low": None, "ci95_high": None, "significant": False})
                continue
            d, lo, hi = _paired_bootstrap(a, b, seed, n_boot)
            am = statistics.fmean(a)
            comps.append({
                "condition": c["id"], "vs": base_id, "metric": name,
                "baseline_mean": _r(am), "condition_mean": _r(statistics.fmean(b)),
                "diff_mean": _r(d), "rel_change_pct": _r(100 * d / am, 2) if am else None,
                "ci95_low": _r(lo), "ci95_high": _r(hi), "significant": bool(lo > 0 or hi < 0),
            })
    return {"by_condition": by_cond, "by_category": by_cat, "comparisons": comps, "disclaimer": DISCLAIMER}
