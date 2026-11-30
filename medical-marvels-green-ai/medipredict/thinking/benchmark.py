"""Run quick / thinking / auto conditions on one question set through Ollama.

Fairness controls
  * Every request is a fresh chat (system + one user turn), same messages,
    same sampling options and the same output cap (num_predict) in every
    condition. Only Ollama's `think` field differs.
  * Conditions are interleaved per (repeat, question) in a seeded random order.
  * The model is loaded and warmed up in both modes before measuring
    (warm-up answers are not recorded), and idle GPU power is measured first.
  * For "auto", the energy/timing window opens BEFORE the routing decision,
    so routing overhead is included in energy, time-to-first-answer and total
    time.
Nothing but the visible answer is saved: reasoning text is discarded on arrival.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import platform
import random
import statistics
import time
from pathlib import Path

from .gpu import GpuEnergyMeter
from .grading import answer_flags, answer_hash, auto_grade, count_sentences
from .ollama import OllamaClient
from .prompts import SYSTEM_PROMPT, messages_for
from .router import RoutingRule

FIELDS = [
    "run_id", "model", "model_digest", "question_set", "condition", "think_requested", "route_reason", "router_s",
    "question_id", "repeat", "order_index", "answer", "answer_hash", "answer_sentences",
    "thinking_observed", "thinking_via", "thinking_chars", "empty_think_block",
    "output_tokens", "prompt_tokens", "ttfa_s", "total_s", "done_reason", "load_s",
    "energy_wh", "energy_wh_above_idle", "energy_label", "avg_w", "peak_vram_mib", "energy_window_s",
    "flags", "error", "auto_score", "auto_method", "human_score", "score", "score_method",
]
WARMUP_QUESTION = {"id": "warmup", "question": "In one sentence, what is the function of red blood cells?"}


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def run_benchmark(cfg: dict, items: list[dict], question_set: str, conditions: list[str], out_dir: Path,
                  client: OllamaClient | None = None, meter: GpuEnergyMeter | None = None,
                  rule: RoutingRule | None = None, log=print) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    client = client or OllamaClient(cfg["ollama_url"], timeout=float(cfg.get("request_timeout_s", 900)))
    e = cfg.get("energy", {})
    meter = meter or GpuEnergyMeter(int(e.get("gpu_index", 0)), tuple(e.get("prefer", ["nvml", "nvidia-smi"])),
                                    float(e.get("sample_interval_s", 0.1)))
    if "auto" in conditions and rule is None:
        rule = RoutingRule.load(cfg["router_rule"])
    model = cfg["model"]
    options = dict(cfg["sampling"], num_predict=int(cfg["num_predict"]))
    keep_alive = cfg.get("keep_alive", "30m")
    run_id = cfg.get("run_id") or dt.datetime.now().strftime("%Y%m%d-%H%M%S")

    meta = {"run_id": run_id, "started_utc": _now(), "question_set": question_set, "n_questions": len(items),
            "conditions": conditions, "model": model, "options": options, "keep_alive": keep_alive,
            "system_prompt": SYSTEM_PROMPT, "repeats": int(cfg["repeats"]), "platform": platform.platform(),
            "router_rule": rule.to_json() if rule else None, "gpu": meter.info()}
    try:
        meta["ollama_version"] = client.version()
        show = client.show(model)
        meta["model_capabilities"] = show.get("capabilities")
        meta["model_details"] = show.get("details")
        meta["model_digest"] = client.digest(model)
    except Exception as ex:  # recorded, not fatal: the chat calls will surface real problems
        meta["ollama_probe_error"] = f"{type(ex).__name__}: {ex}"
    caps = meta.get("model_capabilities")
    if caps is not None and "thinking" not in caps and any(c != "quick" for c in conditions):
        raise RuntimeError(f"{model} does not report the 'thinking' capability: {caps}")

    log(f"Warm-up ({model}) ...")
    for think in (False, True):
        w = client.chat(model, messages_for(WARMUP_QUESTION), think, options, keep_alive)
        if w.error:
            raise RuntimeError(f"warm-up failed (think={think}): {w.error}")
    idle_s = float(e.get("idle_measure_s", 10))
    idle = meter.measure_idle(idle_s) if idle_s > 0 else None
    idle_w = idle.avg_w if idle else None
    meta["idle_w"] = idle_w
    meta["idle_label"] = idle.label if idle else "not measured"
    log(f"Idle GPU power: {idle_w if idle_w is not None else 'n/a'} W [{meta['idle_label']}]")

    rng = random.Random(int(cfg.get("shuffle_seed", 0)))
    cooldown = float(cfg.get("cooldown_s", 0))
    rows, order_index = [], 0
    for repeat in range(int(cfg["repeats"])):
        pairs = [(it, c) for it in items for c in conditions]
        rng.shuffle(pairs)
        for it, cond in pairs:
            if cooldown:
                time.sleep(cooldown)
            meter.start()
            t_route = time.perf_counter()
            if cond == "auto":
                mode, reason = rule.decide(it)
            else:
                mode, reason = cond, "fixed condition"
            router_s = time.perf_counter() - t_route
            think = mode == "thinking"
            res = client.chat(model, messages_for(it), think, options, keep_alive)
            energy = meter.stop()

            score, method = auto_grade(it, res.answer, float(cfg.get("key_fact_pass_threshold", 0.5)))
            above = None
            if energy.wh is not None and idle_w is not None:
                above = energy.wh - idle_w * energy.seconds / 3600
            row = {
                "run_id": run_id, "model": model, "model_digest": meta.get("model_digest", ""),
                "question_set": question_set, "condition": cond, "think_requested": think,
                "route_reason": reason, "router_s": round(router_s, 6),
                "question_id": it["id"], "repeat": repeat, "order_index": order_index,
                "answer": res.answer, "answer_hash": answer_hash(it["id"], res.answer),
                "answer_sentences": count_sentences(res.answer),
                "thinking_observed": res.thinking_observed, "thinking_via": res.thinking_via,
                "thinking_chars": res.thinking_chars, "empty_think_block": res.empty_think_block,
                "output_tokens": res.output_tokens, "prompt_tokens": res.prompt_tokens,
                # auto: include routing time; quick/thinking: router_s is ~0 and added too, for symmetry
                "ttfa_s": None if res.ttfa_s is None else round(res.ttfa_s + router_s, 4),
                "total_s": round(res.total_s + router_s, 4),
                "done_reason": res.done_reason, "load_s": res.load_s,
                "energy_wh": None if energy.wh is None else round(energy.wh, 6),
                "energy_wh_above_idle": None if above is None else round(above, 6),
                "energy_label": energy.label, "avg_w": None if energy.avg_w is None else round(energy.avg_w, 1),
                "peak_vram_mib": energy.peak_vram_mib, "energy_window_s": round(energy.seconds, 4),
                "flags": "|".join(answer_flags(res.answer, res.done_reason, res.error, think, res.thinking_observed)),
                "error": res.error, "auto_score": score, "auto_method": method, "human_score": None,
                "score": score, "score_method": method,
            }
            rows.append(row)
            order_index += 1
            log(f"[{order_index}/{len(items) * len(conditions) * int(cfg['repeats'])}] {cond:<8} {it['id']:<10} "
                f"think={think!s:<5} tok={res.output_tokens} t={row['total_s']}s "
                f"Wh={row['energy_wh']} {row['flags'] or 'ok'}")

    meta["finished_utc"] = _now()
    write_outputs(out_dir, rows, meta, {it["id"]: it for it in items})
    return {"rows": rows, "meta": meta}


# --------------------------------------------------------------------------- outputs
def write_outputs(out_dir: Path, rows: list[dict], meta: dict, items: dict) -> None:
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    with open(out_dir / "questions_used.json", "w", encoding="utf-8") as fh:
        json.dump({"questions": list(items.values())}, fh, indent=2, ensure_ascii=False)
    summary = summarize(rows)
    if summary:
        with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
    (out_dir / "report.md").write_text(render_report(rows, summary, meta, items), encoding="utf-8")


def read_results(out_dir: Path) -> tuple[list[dict], dict, dict]:
    def conv(r):
        for k in ("energy_wh", "energy_wh_above_idle", "total_s", "ttfa_s", "router_s", "avg_w", "auto_score",
                  "human_score", "score", "peak_vram_mib", "energy_window_s", "load_s"):
            r[k] = None if r.get(k) in ("", "None", None) else float(r[k])
        for k in ("output_tokens", "prompt_tokens", "thinking_chars", "repeat", "order_index", "answer_sentences"):
            r[k] = None if r.get(k) in ("", "None", None) else int(float(r[k]))
        for k in ("think_requested", "thinking_observed", "empty_think_block"):
            r[k] = str(r.get(k)) == "True"
        return r

    with open(out_dir / "results.csv", newline="", encoding="utf-8") as fh:
        rows = [conv(r) for r in csv.DictReader(fh)]
    meta = json.loads((out_dir / "run_metadata.json").read_text())
    items = {it["id"]: it for it in json.loads((out_dir / "questions_used.json").read_text())["questions"]}
    return rows, meta, items


def apply_human_grades(out_dir: Path, grades: dict[str, float]) -> int:
    rows, meta, items = read_results(out_dir)
    n = 0
    for r in rows:
        if r["answer_hash"] in grades:
            r["human_score"], r["score"], r["score_method"] = grades[r["answer_hash"]], grades[r["answer_hash"]], "human"
            n += 1
    write_outputs(out_dir, rows, meta, items)
    return n


def _vals(rows, k):
    return [r[k] for r in rows if r.get(k) is not None]


def _mean(xs):
    return round(statistics.fmean(xs), 6) if xs else None


def _median(xs):
    return round(statistics.median(xs), 6) if xs else None


def _rate(rows, pred):
    return round(sum(1 for r in rows if pred(r)) / len(rows), 4) if rows else None


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for cond in sorted({r["condition"] for r in rows}, key=["quick", "thinking", "auto"].index):
        rs = [r for r in rows if r["condition"] == cond]
        graded = [r for r in rs if r["score"] is not None]
        out.append({
            "condition": cond,
            "n_answers": len(rs),
            "n_graded": len(graded),
            "accuracy": _mean([r["score"] for r in graded]),
            "grading": "+".join(sorted({r["score_method"] for r in graded})) or "none",
            "energy_wh_mean": _mean(_vals(rs, "energy_wh")),
            "energy_wh_median": _median(_vals(rs, "energy_wh")),
            "energy_wh_above_idle_mean": _mean(_vals(rs, "energy_wh_above_idle")),
            "energy_label": "+".join(sorted({r["energy_label"] for r in rs})),
            "total_s_mean": _mean(_vals(rs, "total_s")),
            "total_s_median": _median(_vals(rs, "total_s")),
            "ttfa_s_mean": _mean(_vals(rs, "ttfa_s")),
            "ttfa_s_median": _median(_vals(rs, "ttfa_s")),
            "output_tokens_mean": _mean(_vals(rs, "output_tokens")),
            "router_s_mean": _mean(_vals(rs, "router_s")),
            "share_think_requested": _rate(rs, lambda r: r["think_requested"]),
            "thinking_observed_rate": _rate(rs, lambda r: r["thinking_observed"]),
            "truncated_rate": _rate(rs, lambda r: "truncated" in (r["flags"] or "")),
            "missing_rate": _rate(rs, lambda r: "missing_answer" in (r["flags"] or "")),
            "over_3_sentences_rate": _rate(rs, lambda r: "over_3_sentences" in (r["flags"] or "")),
            "error_rate": _rate(rs, lambda r: bool(r["error"])),
        })
    return out


def per_question(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        d = out.setdefault(r["question_id"], {}).setdefault(r["condition"], {"wh": [], "score": [], "s": [], "think": []})
        if r["energy_wh"] is not None:
            d["wh"].append(r["energy_wh"])
        if r["score"] is not None:
            d["score"].append(r["score"])
        d["s"].append(r["total_s"])
        d["think"].append(r["think_requested"])
    return out


def _fmt(v, nd=4):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}g}"
    return str(v)


def render_report(rows: list[dict], summary: list[dict], meta: dict, items: dict) -> str:
    L = [f"# Qwen3 quick vs thinking — run `{meta['run_id']}`", "",
         "> Research prototype output. Not clinically validated.", "",
         f"* Model: `{meta['model']}` (digest `{meta.get('model_digest', '')[:12]}`), Ollama {meta.get('ollama_version', '?')}",
         f"* GPU: {meta['gpu'].get('gpu')} — energy: **{meta['gpu'].get('energy_method')}**; idle {_fmt(meta.get('idle_w'))} W",
         f"* Question set: `{meta['question_set']}` ({meta['n_questions']} questions), repeats: {meta['repeats']}",
         f"* Same messages, options and cap in every condition: `{json.dumps(meta['options'])}`", ""]
    if meta.get("router_rule"):
        L += [f"* Router: `{meta['router_rule'].get('rule')}`", ""]
    cols = ["condition", "n_answers", "n_graded", "accuracy", "grading", "energy_wh_mean", "energy_wh_above_idle_mean",
            "total_s_mean", "ttfa_s_mean", "output_tokens_mean", "share_think_requested", "thinking_observed_rate",
            "truncated_rate", "missing_rate", "over_3_sentences_rate", "router_s_mean"]
    L += ["## Summary", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    L += ["| " + " | ".join(_fmt(s.get(c)) for c in cols) + " |" for s in summary]
    if not any(s["n_graded"] for s in summary):
        L += ["", "**No answers are graded yet**, so accuracy is not reported. Export a blind grading sheet "
                  "(`scripts/qwen3_grade.py export`) and import the grades."]

    pq = per_question(rows)
    worse, flipped = [], []
    for qid, conds in sorted(pq.items()):
        q, t = conds.get("quick"), conds.get("thinking")
        if not (q and t and q["wh"] and t["wh"]):
            continue
        wq, wt = statistics.fmean(q["wh"]), statistics.fmean(t["wh"])
        sq = statistics.fmean(q["score"]) if q["score"] else None
        st = statistics.fmean(t["score"]) if t["score"] else None
        if st is not None and wt > wq and st < 1:
            worse.append((qid, wq, wt, sq, st))
        if sq is not None and st is not None and sq > st:
            flipped.append((qid, sq, st))
    L += ["", "## Thinking used more energy and was still not fully correct", ""]
    if worse:
        L += ["| question | Wh quick | Wh thinking | score quick | score thinking |", "|---|---|---|---|---|"]
        L += [f"| {q} | {_fmt(a)} | {_fmt(b)} | {_fmt(c)} | {_fmt(d)} |" for q, a, b, c, d in worse]
    else:
        L += ["None found (or not graded yet)."]
    L += ["", "## Quick was better than thinking", ""]
    L += [f"* {q}: quick {_fmt(a)} vs thinking {_fmt(b)}" for q, a, b in flipped] or ["None found (or not graded yet)."]

    if any(r["condition"] == "auto" for r in rows):
        L += ["", "## Auto routing decisions", "", "| question | routed to | reason |", "|---|---|---|"]
        seen = set()
        for r in rows:
            if r["condition"] == "auto" and r["question_id"] not in seen:
                seen.add(r["question_id"])
                L.append(f"| {r['question_id']} | {'thinking' if r['think_requested'] else 'quick'} | {r['route_reason']} |")

    flagged = [r for r in rows if r["flags"]]
    L += ["", f"## Flagged answers ({len(flagged)})", ""]
    L += [f"* {r['condition']} / {r['question_id']} / repeat {r['repeat']}: {r['flags']}" for r in flagged[:200]] or ["None."]
    L += ["", "## Notes", "",
          "* Energy is whole-GPU energy during the answer window (includes idle draw); "
          "`energy_wh_above_idle` subtracts the idle power measured before the run.",
          "* `output_tokens` is Ollama's eval_count: all generated tokens, including thinking tokens.",
          "* Time to first visible answer excludes thinking: in thinking mode it starts after reasoning ends.",
          "* Reasoning text is never saved; only whether it occurred and its character count.",
          "* Fewer tokens or less memory do not by themselves imply less energy; only the energy columns do."]
    return "\n".join(L) + "\n"
