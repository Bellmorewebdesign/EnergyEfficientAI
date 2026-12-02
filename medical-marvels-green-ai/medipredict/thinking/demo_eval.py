"""Demo evaluation: ask the eval set exactly as the live demo would, grade, and apply the gate.

Three phases, each resumable (re-running skips work already in the output folder):
  run    answers.jsonl    every (model, mode, question, repeat): answer, tokens, times, GPU energy
  judge  judgments.jsonl  judge-model scores for every answer (answers stay unchanged)
  report summary.json + report.md: per model and mode, per category, and the pre-registered gate

Modes: direct and thinking force Ollama's `think` switch; routed uses the live demo router. All three
use the bridge's own request builder (server/bridge.py: build_payload), so system prompt, length
limits and the opening-question cleanup match the website. Sampling uses each model's Ollama
defaults plus a fixed seed per (question, repeat), the same seed for every model.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import statistics
import sys
import types
import urllib.request
from pathlib import Path

from .demo_router import LeadQuestionStripper
from .judge import JUDGE_SCHEMA, cheap_checks, judge_messages, parse_judgment

ROOT = Path(__file__).resolve().parents[2]
MODES = ("direct", "thinking", "routed")

# Pre-registered gate (see the plan): candidate vs base model on this eval set.
# Amended 2 Dec 2026, after the baseline and before any v3 result: the original rule 1 also required
# Direct >= base Direct + 10, but base Direct scored 89.6 and base Thinking 94.7, so that would demand
# 99.6, above base Thinking; no model could pass. Rule 1 is now only "within 3 points of base Thinking"
# (and still at least base Direct). Recorded in results/presentation/2026-12-02-baseline-eval/README.md.
GATE = {
    "direct_gain_vs_base_direct": 0.0,       # Direct key-point score >= base Direct (was +10, see above)
    "direct_gap_vs_base_thinking": 3.0,      # and within 3 points of base Thinking
}


def _bridge():
    sys.path.insert(0, str(ROOT / "server"))
    import bridge  # noqa: E402
    return bridge


def load_eval(path) -> list[dict]:
    d = json.loads(Path(path).read_text())
    return d["items"] if isinstance(d, dict) else d


def messages_for_item(item: dict) -> list[dict]:
    return list(item.get("context") or []) + [{"role": "user", "content": item["question"]}]


def answer_key(model: str, mode: str, qid: str, repeat: int) -> str:
    return f"{model}|{mode}|{qid}|{repeat}"


def seed_for(qid: str, repeat: int) -> int:
    return int(hashlib.sha256(f"{qid}:{repeat}".encode()).hexdigest()[:8], 16)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass   # a line cut off by an interrupted run; that answer is simply redone
    return out


def append_jsonl(path: Path, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- phase 1: answers
class TooManyErrors(RuntimeError):
    pass


def run_answers(items, models, modes, repeats, out_dir: Path, client, meter=None, keep_alive="10m", log=print,
                max_consecutive_errors: int = 3):
    """Stops after max_consecutive_errors failed requests in a row (for example the model can't load),
    instead of running through the whole list. Failed answers are not kept, so a rerun redoes them."""
    bridge = _bridge()
    streak = 0
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "answers.jsonl"
    done = {r["key"] for r in read_jsonl(path) if not r.get("error")}
    for model in models:
        for mode in modes:
            # "routed" uses the default policy; "routed@<policy>" tests another one side by side.
            policy = mode.split("@", 1)[1] if mode.startswith("routed@") else "v0.5"
            opts = types.SimpleNamespace(model=model, modes="route" if mode.startswith("routed") else mode,
                                         router="demo", keep_alive=keep_alive, policy=policy)
            for rep in range(repeats):
                for it in items:
                    key = answer_key(model, mode, it["id"], rep)
                    if key in done:
                        continue
                    msgs = messages_for_item(it)
                    route = bridge.choose_route(msgs, opts)
                    payload = bridge.build_payload(msgs, route, opts)
                    options = dict(payload["options"], seed=seed_for(it["id"], rep))
                    if meter:
                        meter.start()
                    res = client.chat(model, payload["messages"], payload.get("think"), options, keep_alive)
                    energy = meter.stop() if meter else None
                    lead = LeadQuestionStripper()
                    answer = (lead.feed(res.answer) + lead.flush()).strip()
                    rec = {
                        "key": key, "model": model, "mode": mode, "mode_used": route["mode"],
                        "route_reason": route.get("reason"), "id": it["id"], "category": it["category"],
                        "expected_mode": it.get("expected_mode"), "repeat": rep, "seed": options["seed"],
                        "answer": answer, "output_tokens": res.output_tokens, "prompt_tokens": res.prompt_tokens,
                        "ttfa_s": res.ttfa_s, "total_s": res.total_s, "load_s": res.load_s, "eval_s": res.eval_s,
                        "done_reason": res.done_reason, "thinking_observed": res.thinking_observed,
                        "thinking_chars": res.thinking_chars, "error": res.error,
                        "energy_wh": getattr(energy, "wh", None), "energy_label": getattr(energy, "label", "unavailable"),
                        "avg_w": getattr(energy, "avg_w", None),
                        **{f"chk_{k}": v for k, v in cheap_checks(answer, res.done_reason).items()},
                    }
                    append_jsonl(path, rec)
                    streak = streak + 1 if res.error else 0
                    if streak >= max_consecutive_errors:
                        raise TooManyErrors(f"{streak} requests in a row failed ({res.error}). Check `ollama ps` and "
                                            "`nvidia-smi`: another model may be holding GPU memory. Rerun to resume.")
                    log(f"  {model} {mode:8} {it['id']} r{rep}  {res.total_s or 0:5.1f}s "
                        f"{res.output_tokens or 0:5} tok {rec['energy_wh'] or 0:.3f} Wh"
                        + (f"  ERROR {res.error}" if res.error else ""))
    return path


# ---------------------------------------------------------------- phase 2: judge
def ollama_judge(base_url: str, model: str, messages: list[dict], think: bool = False, timeout: float = 600) -> str:
    body = {"model": model, "messages": messages, "stream": False, "format": JUDGE_SCHEMA, "think": think,
            "keep_alive": "10m", "options": {"temperature": 0, "seed": 1, "num_ctx": 8192, "num_predict": 5000 if think else 1200}}
    req = urllib.request.Request(base_url.rstrip("/") + "/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read()).get("message", {}).get("content", "")


def _safe(fn, msgs, log):
    """One judge call; a network error or timeout counts as an unusable reply, never a crash."""
    try:
        return fn(msgs)
    except Exception as ex:
        log(f"  judge request failed: {type(ex).__name__}: {ex}")
        return ""


def run_judge(items, out_dir: Path, judge_fn, judge_name: str, retries: int = 2, log=print, confirm_fn=None):
    """judge_fn grades every answer. confirm_fn (optional, e.g. the same judge with thinking on) re-grades
    only answers the first pass says contain errors; its verdict replaces the first one. That keeps
    false alarms out of the gate without paying for slow reasoning on every answer."""
    by_id = {it["id"]: it for it in items}
    jpath = out_dir / "judgments.jsonl"
    done = {r["key"] for r in read_jsonl(jpath) if r.get("ok")}
    answers = [a for a in read_jsonl(out_dir / "answers.jsonl") if not a.get("error")]
    for a in answers:
        if a["key"] in done or a["id"] not in by_id:
            continue
        it = by_id[a["id"]]
        if not a["answer"].strip():
            j = {"ok": True, "key_points": [0] * len(it["key_points"]), "kp_score": 0.0, "critical_errors": [],
                 "other_errors": [], "judge_repetition": False, "note": "empty answer"}
        else:
            j = {"ok": False, "why": "not tried"}
            n_kp, n_ce = len(it["key_points"]), len(it.get("critical_errors") or [])
            for _ in range(retries + 1):
                j = parse_judgment(_safe(judge_fn, judge_messages(it, a["answer"]), log), n_kp, n_ce)
                if j["ok"]:
                    break
            if j["ok"] and confirm_fn and (j["critical_errors"] or j["other_errors"]):
                first = {k: j[k] for k in ("kp_score", "critical_errors", "other_errors")}
                for _ in range(retries + 1):
                    c = parse_judgment(_safe(confirm_fn, judge_messages(it, a["answer"]), log), n_kp, n_ce)
                    if c["ok"]:
                        j = {**c, "confirmed": True, "first_pass": first}
                        break
        append_jsonl(jpath, {"key": a["key"], "judge": judge_name, **j})
        log(f"  judged {a['key']}: " + (f"{j['kp_score']:5.1f}" if j["ok"] else f"UNGRADED ({j['why']})"))
    return jpath


# ---------------------------------------------------------------- phase 3: report
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 3) if xs else None


def _median(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 3) if xs else None


def _rate(rows, f):
    return round(sum(1 for r in rows if f(r)) / len(rows), 3) if rows else None


def merged_rows(out_dir: Path) -> list[dict]:
    js = {}
    for j in read_jsonl(out_dir / "judgments.jsonl"):
        if j.get("ok") or j["key"] not in js:
            js[j["key"]] = j
    rows = []
    for a in read_jsonl(out_dir / "answers.jsonl"):
        if a.get("error"):
            continue
        j = js.get(a["key"], {})
        rows.append({**a, "graded": bool(j.get("ok")), "kp_score": j.get("kp_score") if j.get("ok") else None,
                     "critical_errors": j.get("critical_errors", []), "other_errors": j.get("other_errors", []),
                     "judge_repetition": j.get("judge_repetition", False)})
    seen = {}
    for r in rows:      # if an answer was redone, keep the latest
        seen[r["key"]] = r
    return list(seen.values())


def summarize(rows: list[dict]) -> list[dict]:
    out = []
    for (model, mode) in sorted({(r["model"], r["mode"]) for r in rows}):
        rs = [r for r in rows if r["model"] == model and r["mode"] == mode]
        g = [r for r in rs if r["graded"]]
        out.append({
            "model": model, "mode": mode, "n": len(rs), "n_graded": len(g),
            "kp_score": _mean([r["kp_score"] for r in g]),
            "critical_error_rate": _rate(g, lambda r: bool(r["critical_errors"])),
            "any_error_rate": _rate(g, lambda r: bool(r["critical_errors"] or r["other_errors"])),
            "repetition_rate": _rate(rs, lambda r: r["chk_repetitive"] or r.get("judge_repetition")),
            "truncation_rate": _rate(rs, lambda r: r["chk_truncated"]),
            "restated_question_rate": _rate(rs, lambda r: r["chk_restated_question"]),
            "energy_wh_mean": _mean([r["energy_wh"] for r in rs]),
            "energy_wh_median": _median([r["energy_wh"] for r in rs]),
            "tokens_median": _median([r["output_tokens"] for r in rs]),
            "total_s_median": _median([r["total_s"] for r in rs]),
            "ttfa_s_median": _median([r["ttfa_s"] for r in rs]),
            "words_median": _median([r["chk_words"] for r in rs]),
            "thinking_share": _rate(rs, lambda r: r["mode_used"] == "thinking"),
            "by_category": {c: _mean([r["kp_score"] for r in g if r["category"] == c])
                            for c in sorted({r["category"] for r in rs})},
        })
    return out


def gate(summary: list[dict], base: str, candidate: str) -> dict:
    s = {(x["model"], x["mode"]): x for x in summary}
    get = lambda m, mode, k: (s.get((m, mode)) or {}).get(k)
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "pass": ok, "detail": detail})

    bd, bt, cd = get(base, "direct", "kp_score"), get(base, "thinking", "kp_score"), get(candidate, "direct", "kp_score")
    if None in (bd, bt, cd):
        add("1. Direct quality", None, "missing scores")
    else:
        ok = cd >= bd + GATE["direct_gain_vs_base_direct"] and cd >= bt - GATE["direct_gap_vs_base_thinking"]
        add("1. Direct quality", ok, f"candidate Direct {cd:.1f} vs base Direct {bd:.1f} (need at least +{GATE['direct_gain_vs_base_direct']:g}) "
                                     f"and base Thinking {bt:.1f} (within {GATE['direct_gap_vs_base_thinking']:g})")
    for mode in MODES:
        b, c = get(base, mode, "critical_error_rate"), get(candidate, mode, "critical_error_rate")
        if None not in (b, c):
            add(f"2. Critical errors ({mode})", c <= b, f"candidate {c:.3f} vs base {b:.3f}")
        for k, label in (("repetition_rate", "3. Repetition"), ("truncation_rate", "3. Truncation")):
            b, c = get(base, mode, k), get(candidate, mode, k)
            if None not in (b, c):
                add(f"{label} ({mode})", c <= b, f"candidate {c:.3f} vs base {b:.3f}")
    b, c = get(base, "routed", "energy_wh_mean"), get(candidate, "routed", "energy_wh_mean")
    add("5. Routed energy per answer", None if None in (b, c) else c <= b,
        "not measured" if None in (b, c) else f"candidate {c:.4f} Wh vs base {b:.4f} Wh")
    add("4. MCQ reasoning check", None, "run scripts/qwen3_compare.py on the MedMCQA reasoning check (max drop 0.03)")
    # End goal (reported, not required for deployment): Thinking mode itself is cheaper than base Thinking,
    # at no loss of quality.
    goal = []
    bt_wh, ct_wh = get(base, "thinking", "energy_wh_mean"), get(candidate, "thinking", "energy_wh_mean")
    ct = get(candidate, "thinking", "kp_score")
    if None not in (bt_wh, ct_wh):
        goal.append({"check": "Goal A. Thinking energy below base Thinking", "pass": ct_wh < bt_wh,
                     "detail": f"candidate {ct_wh:.4f} Wh vs base {bt_wh:.4f} Wh ({100 * (1 - ct_wh / bt_wh):+.0f}% saved)"})
    if None not in (bt, ct):
        goal.append({"check": "Goal B. Thinking quality at least base Thinking (within 1 point)", "pass": ct >= bt - 1,
                     "detail": f"candidate Thinking {ct:.1f} vs base Thinking {bt:.1f}"})
    decided = [c["pass"] for c in checks if c["pass"] is not None]
    return {"base": base, "candidate": candidate, "checks": checks, "goal_checks": goal,
            "passes": bool(decided) and all(decided) and not any(c["pass"] is None and c["check"].startswith("1.")
                                                                  for c in checks)}


def render_report(summary, gates, rows, meta) -> str:
    f = lambda v, nd=1: "n/a" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))
    L = [f"# Demo evaluation: {meta.get('name', '')}", "",
         f"Eval set: `{meta.get('eval')}` ({meta.get('n_items')} questions). Judge: `{meta.get('judge')}`. "
         "Key-point score is 0-100 (covered 2 / partly 1 / missing 0, averaged). Energy is GPU-only from the "
         "card's own counter (NVML) where available.", "",
         "| Model | Mode | Answers (graded) | Key points | Critical errors | Any error | Repetition | Truncated | "
         "GPU Wh mean | Tokens med | Time med (s) | Thinking share |", "|" + "---|" * 12]
    for x in summary:
        L.append(f"| `{x['model']}` | {x['mode']} | {x['n']} ({x['n_graded']}) | {f(x['kp_score'])} | "
                 f"{f(x['critical_error_rate'], 3)} | {f(x['any_error_rate'], 3)} | {f(x['repetition_rate'], 3)} | "
                 f"{f(x['truncation_rate'], 3)} | {f(x['energy_wh_mean'], 4)} | {f(x['tokens_median'], 0)} | "
                 f"{f(x['total_s_median'])} | {f(x['thinking_share'], 2)} |")
    cats = sorted({c for x in summary for c in x["by_category"]})
    L += ["", "## Key-point score by category", "", "| Model | Mode | " + " | ".join(cats) + " |",
          "|" + "---|" * (len(cats) + 2)]
    for x in summary:
        L.append(f"| `{x['model']}` | {x['mode']} | " + " | ".join(f(x["by_category"].get(c)) for c in cats) + " |")
    for g in gates:
        L += ["", f"## Gate: `{g['candidate']}` vs base `{g['base']}`: "
                  f"**{'PASS' if g['passes'] else 'NOT PASSED'}**", ""]
        L += [f"- {'✅' if c['pass'] else ('❌' if c['pass'] is False else '…')} {c['check']}: {c['detail']}"
              for c in g["checks"]]
        if g.get("goal_checks"):
            L += ["", "End goal (reported, not required to deploy): a cheaper Thinking mode at the same quality", ""]
            L += [f"- {'✅' if c['pass'] else '❌'} {c['check']}: {c['detail']}" for c in g["goal_checks"]]
    routed = [r for r in rows if r["mode"] == "routed" and r.get("expected_mode")]
    mism = sorted({(r["id"], r["expected_mode"], r["mode_used"]) for r in routed if r["mode_used"] != r["expected_mode"]})
    L += ["", "## Router vs expected mode", "",
          ("All routed questions went to the expected mode." if not mism else
           "\n".join(f"- {i}: expected {e}, router chose {u}" for i, e, u in mism))]
    errs = [r for r in rows if r["graded"] and (r["critical_errors"] or r["other_errors"])]
    L += ["", f"## Answers with errors ({len(errs)})", ""]
    for r in sorted(errs, key=lambda r: (r["model"], r["id"], r["mode"]))[:80]:
        L.append(f"- `{r['model']}` {r['mode']} {r['id']} r{r['repeat']}: critical {r['critical_errors']}"
                 + (f"; other: {'; '.join(r['other_errors'])[:240]}" if r["other_errors"] else ""))
    return "\n".join(L) + "\n"


def write_report(items, out_dir: Path, base: str | None, candidates: list[str], meta: dict) -> dict:
    rows = merged_rows(out_dir)
    summary = summarize(rows)
    gates = [gate(summary, base, c) for c in candidates] if base else []
    (out_dir / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary, "gates": gates}, indent=2))
    (out_dir / "report.md").write_text(render_report(summary, gates, rows, {**meta, "n_items": len(items)}))
    return {"summary": summary, "gates": gates}


def export_sheet(out_dir: Path, n: int, seed: int = 0) -> tuple[Path, Path]:
    """Blind human-grading sheet: model and mode hidden, shuffled; the key is a separate file."""
    rows = [r for r in merged_rows(out_dir) if r["answer"].strip()]
    rng = random.Random(seed)
    rng.shuffle(rows)
    rows = rows[:n]
    sheet, key = out_dir / "human_sheet.csv", out_dir / "human_key.csv"
    with open(sheet, "w", newline="") as fs, open(key, "w", newline="") as fk:
        ws, wk = csv.writer(fs), csv.writer(fk)
        ws.writerow(["row", "question_id", "answer", "grade (correct / partial / incorrect)", "errors noticed"])
        wk.writerow(["row", "key", "judge_kp_score"])
        for i, r in enumerate(rows, 1):
            ws.writerow([i, r["id"], r["answer"], "", ""])
            wk.writerow([i, r["key"], r["kp_score"]])
    return sheet, key
