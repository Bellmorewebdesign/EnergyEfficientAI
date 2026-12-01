"""Auto-generated per-run Markdown report. Findings are derived only from the data."""

from __future__ import annotations

from pathlib import Path

from . import DISCLAIMER


def _fmt(v, nd=4):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}g}"
    return str(v)


def _table(rows: list[dict], cols: list[str]) -> str:
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")
    return "\n".join(out)


def findings(summary: dict) -> tuple[list[str], list[str]]:
    """Return (improvements, failed_or_null) as human-readable bullet strings."""
    comps = summary["comparisons"]
    label = {c["condition"]: c["label"] for c in summary["by_condition"]}
    improvements, failed = [], []
    by = {}
    for c in comps:
        by.setdefault(c["condition"], {})[c["metric"]] = c
    for cond, m in by.items():
        e, t, q, w = m["energy_j"], m["generated_tokens_total"], m["quality_score"], m["weights_bytes"]
        name = f"{cond} ({label[cond]})"
        if e["diff_mean"] is None:
            failed.append(f"{name}: energy not comparable (unsupported measurement).")
            continue
        # rel_change_pct is None when the baseline mean is 0 (e.g. a real NVML counter that didn't
        # tick during microsecond mock queries); report the absolute change instead of crashing.
        rel = "n/a" if e["rel_change_pct"] is None else f"{e['rel_change_pct']:+.1f}%"
        e_txt = f"{rel} energy/query ({e['diff_mean']:+.3g} J; 95% CI {e['ci95_low']:+.3g}..{e['ci95_high']:+.3g} J)"
        q_txt = f"quality {q['diff_mean']:+.3f}"
        if e["significant"] and e["diff_mean"] < 0:
            improvements.append(f"{name}: {e_txt}; {q_txt}.")
        elif e["significant"]:
            failed.append(f"{name}: energy INCREASED significantly — {e_txt}; {q_txt}.")
        else:
            failed.append(f"{name}: no significant energy change — {e_txt}; {q_txt}.")
        if t["significant"] and t["diff_mean"] < 0 and not (e["significant"] and e["diff_mean"] < 0):
            failed.append(f"{name}: generated tokens fell {t['rel_change_pct'] if t['rel_change_pct'] is None else format(t['rel_change_pct'], '+.1f')}% but energy did NOT fall significantly.")
        if w["diff_mean"] is not None and w["diff_mean"] < 0 and not (e["significant"] and e["diff_mean"] < 0):
            failed.append(f"{name}: weight memory fell {w['rel_change_pct'] if w['rel_change_pct'] is None else format(w['rel_change_pct'], '+.1f')}% but energy did NOT fall significantly.")
        if q["significant"] and q["diff_mean"] < 0:
            failed.append(f"{name}: answer quality fell significantly ({q_txt}).")
    return improvements, failed


def write_report(path: Path, summary: dict, env: dict, exp_cfg: dict, rows: list[dict]) -> None:
    labels = sorted({r["energy_label"] for r in rows})
    model = env["model"]["name"]
    imp, fail = findings(summary)
    lines = [
        f"# MediPredict-AI v0.1 — experiment report (run `{rows[0]['run_id']}`)",
        "",
        f"> {DISCLAIMER}",
        "",
        f"* Model backend: **{model}**",
        f"* Energy measurement: **{', '.join(labels)}** "
        f"(RAPL={env['measurement_capabilities']['rapl']}, NVML={env['measurement_capabilities']['nvml']})",
        f"* Platform: {env['platform']}, {env['cpu_count']} CPUs, Python {env['python']}",
        f"* Prompts: {len({r['prompt_id'] for r in rows})}, repeats: {exp_cfg['repeats']}, seed: {exp_cfg['seed']}",
        "",
    ]
    if "estimated" in labels:
        lines += ["**Energy values are ESTIMATES** (CPU time × assumed watts per core), not hardware "
                  "measurements. They track CPU time only and cannot show power-draw differences.", ""]
    if model.startswith("mock"):
        lines += ["**Mock model:** answer text, overthinking behaviour and quantization accuracy effects are "
                  "SIMULATED. Only latency/CPU-time responses to token count and dtype are real. Quality "
                  "numbers validate pipeline logic, not any model.", ""]
    lines += [
        "## Per-condition summary", "",
        _table(summary["by_condition"], ["condition", "label", "energy_label", "energy_j_per_query_mean",
                                          "generated_tokens_total_mean", "latency_s_mean", "quality_mean",
                                          "weights_bytes", "verification_rate", "retry_rate", "fallback_rate"]),
        "", "## Paired comparisons vs. A (bootstrap 95% CI)", "",
        _table(summary["comparisons"], ["condition", "metric", "baseline_mean", "condition_mean",
                                         "rel_change_pct", "ci95_low", "ci95_high", "significant"]),
        "", "## Measured improvements", "",
        *([f"* {x}" for x in imp] or ["* None reached significance."]),
        "", "## Failed or null optimizations", "",
        *([f"* {x}" for x in fail] or ["* None."]),
        "", "## Per-category breakdown", "",
        _table(summary["by_category"], ["condition", "category", "energy_j_per_query_mean",
                                         "generated_tokens_total_mean", "quality_mean", "fallback_rate"]),
        "",
    ]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
