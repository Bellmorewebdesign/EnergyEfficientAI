#!/usr/bin/env python3
"""Same Qwen3 adapter, same question: direct (enable_thinking=False) vs thinking (enable_thinking=True).

    python scripts/hf_mode_compare.py --adapter runs/qwen3-smoke/adapter --out results/qwen3/hf_modes_smoke

* Loads Qwen3-8B (4-bit NF4, as trained) + the LoRA adapter ONCE; both modes use that
  same loaded model, the same question, system prompt, sampling settings and output cap.
* Only the chat template's enable_thinking flag differs. Mode order alternates per repeat.
* Per answer: generated tokens (thinking / answer split), latency, GPU energy from the
  NVML energy counter (label recorded; never silently estimated), finish reason, and
  whether any <think> content appeared. Reasoning text is never saved.
* Exit code 1 if direct mode produced any <think> content.

The adapter is labeled from its own training_summary.json (steps, examples). A short
smoke-test adapter is labeled as such. No adapter from this project is clinically validated.
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medipredict import DISCLAIMER  # noqa: E402
from medipredict.config import load_config, resolve_path  # noqa: E402

DEFAULT_QUESTION = "Explain why loop diuretics can cause low potassium levels."
FIELDS = ["run_id", "repeat", "order", "mode", "enable_thinking", "generated_tokens", "thinking_tokens",
          "answer_tokens", "think_content", "finish_reason", "latency_s", "tokens_per_s", "energy_wh",
          "energy_label", "avg_w", "peak_vram_mib", "answer"]


def adapter_provenance(adapter_path: str | None, smoke_max_steps: int = 200) -> dict:
    if not adapter_path:
        return {"adapter": None, "status": "base model only (no adapter)"}
    summ = Path(adapter_path).resolve().parent / "training_summary.json"
    p = {"adapter": str(adapter_path), "training_summary": str(summ) if summ.exists() else None}
    if not summ.exists():
        p["status"] = "UNKNOWN PROVENANCE (no training_summary.json next to the adapter) — not validated"
        return p
    s = json.loads(summ.read_text())
    steps = s.get("global_step") or (s.get("gradient_checks") or {}).get("optimizer_steps_checked")
    if not steps:
        cfg_file = summ.parent / "finetune_config.json"
        if cfg_file.exists():
            ms = json.loads(cfg_file.read_text()).get("training", {}).get("max_steps", -1)
            steps = ms if ms and ms > 0 else None
    p.update({"optimizer_steps": steps, "train_examples": s.get("train_examples"),
              "eval_loss": (s.get("eval_metrics") or {}).get("eval_loss"), "base_model": s.get("base_model")})
    if steps is None:
        p["status"] = "UNKNOWN training length — treat as an unvalidated test adapter"
    elif int(steps) < smoke_max_steps:
        p["status"] = (f"SMOKE-TEST ADAPTER ({steps} optimizer steps on {s.get('train_examples')} examples): "
                       "a plumbing check only — NOT a trained or validated medical model")
    else:
        p["status"] = f"research adapter ({steps} optimizer steps) — NOT clinically validated"
    return p


def run_compare(model, question: str, cap: int, repeats: int, meter, idle_s: float = 5.0, log=print) -> dict:
    """Run both modes on the same loaded model; returns rows + summary."""
    for mode in ("direct", "thinking"):  # warm-up, not recorded
        model.generate(question, max_new_tokens=16, reasoning_budget=16, mode=mode)
    idle = meter.measure_idle(idle_s) if idle_s > 0 else None
    rows = []
    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    for r in range(repeats):
        order = ("direct", "thinking") if r % 2 == 0 else ("thinking", "direct")
        for i, mode in enumerate(order):
            meter.start()
            t0 = time.perf_counter()
            g = model.generate(question, max_new_tokens=cap, reasoning_budget=cap, mode=mode)
            lat = time.perf_counter() - t0
            e = meter.stop()
            row = {"run_id": run_id, "repeat": r, "order": i, "mode": g.mode, "enable_thinking": g.mode == "thinking",
                   "generated_tokens": g.generated_tokens, "thinking_tokens": g.thinking_tokens,
                   "answer_tokens": g.answer_tokens, "think_content": g.think_content,
                   "finish_reason": g.finish_reason, "latency_s": round(lat, 4),
                   "tokens_per_s": round(g.generated_tokens / lat, 2) if lat > 0 else None,
                   "energy_wh": None if e.wh is None else round(e.wh, 6), "energy_label": e.label,
                   "avg_w": None if e.avg_w is None else round(e.avg_w, 1), "peak_vram_mib": e.peak_vram_mib,
                   "answer": g.text}
            if mode == "direct" and (g.think_content or g.thinking_tokens or "<think>" in g.text):
                row["direct_violation"] = True
            rows.append(row)
            log(f"[{r}] {mode:<8} tokens={g.generated_tokens} (think {g.thinking_tokens}) {lat:.2f}s "
                f"Wh={row['energy_wh']} [{e.label}] finish={g.finish_reason} think_content={g.think_content}")

    def agg(mode):
        rs = [x for x in rows if x["mode"] == mode]

        def m(k):
            v = [x[k] for x in rs if x[k] is not None]
            return round(statistics.fmean(v), 6) if v else None

        return {"n": len(rs), "generated_tokens_mean": m("generated_tokens"), "thinking_tokens_mean": m("thinking_tokens"),
                "answer_tokens_mean": m("answer_tokens"), "latency_s_mean": m("latency_s"),
                "energy_wh_mean": m("energy_wh"), "avg_w_mean": m("avg_w"),
                "truncated": sum(x["finish_reason"] == "length" for x in rs),
                "runs_with_think_content": sum(bool(x["think_content"]) for x in rs),
                "energy_labels": sorted({x["energy_label"] for x in rs})}

    direct_ok = not any(x.get("direct_violation") for x in rows)
    return {"rows": rows, "summary": {"direct": agg("direct"), "thinking": agg("thinking")},
            "direct_mode_think_free": direct_ok, "idle_w": idle.avg_w if idle else None,
            "idle_label": idle.label if idle else "not measured"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/hf_qwen3_8b_adapter.json")
    ap.add_argument("--adapter", default=None, help="override adapter_path (e.g. runs/qwen3-smoke/adapter)")
    ap.add_argument("--question", default=DEFAULT_QUESTION)
    ap.add_argument("--max-new-tokens", type=int, default=2048, help="same cap for both modes (thinking included)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--idle-s", type=float, default=5.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    mcfg = copy.deepcopy(cfg["model"])
    if args.adapter:
        mcfg["hf"]["adapter_path"] = args.adapter
    from medipredict.models import build_model
    from medipredict.thinking.gpu import GpuEnergyMeter

    model = build_model(mcfg)
    if not getattr(model, "supports_thinking_modes", False):
        print("This config's model has no thinking modes (prompt_style must be 'qwen3').")
        return 2
    prov = adapter_provenance(mcfg["hf"].get("adapter_path") and str(resolve_path(mcfg["hf"]["adapter_path"])))
    meter = GpuEnergyMeter()
    print(f"Model: {model.name} [{model._precision}] on {model.device}; energy: {meter.method}")
    print(f"Adapter: {prov['status']}")
    res = run_compare(model, args.question, args.max_new_tokens, args.repeats, meter, args.idle_s)

    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(res["rows"])
    meta = {"model": model.describe(), "precision": model._precision, "adapter_provenance": prov,
            "question": args.question, "max_new_tokens": args.max_new_tokens, "repeats": args.repeats,
            "gpu": meter.info(), "idle_w": res["idle_w"], "idle_label": res["idle_label"],
            "template_check": model.template_check, "summary": res["summary"],
            "direct_mode_think_free": res["direct_mode_think_free"], "disclaimer": DISCLAIMER}
    (out / "summary.json").write_text(json.dumps(meta, indent=2, default=str))
    sd, st = res["summary"]["direct"], res["summary"]["thinking"]
    lines = [f"# Qwen3 direct vs thinking — same adapter, same question", "",
             f"> {DISCLAIMER}", f"> Adapter: **{prov['status']}**", "",
             f"* Model: `{model.name}` ({model._precision}, {model.device}); energy: **{meter.method}**",
             f"* Question: {args.question}", f"* Same cap ({args.max_new_tokens} new tokens, thinking included) and "
             f"sampling in both modes: `{json.dumps(model.generation)}`", "",
             "| mode | n | generated tokens | thinking tokens | answer tokens | latency s | GPU Wh | avg W | truncated | runs with <think> content |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, a in (("direct (enable_thinking=False)", sd), ("thinking (enable_thinking=True)", st)):
        lines.append(f"| {name} | {a['n']} | {a['generated_tokens_mean']} | {a['thinking_tokens_mean']} | "
                     f"{a['answer_tokens_mean']} | {a['latency_s_mean']} | {a['energy_wh_mean']} | {a['avg_w_mean']} | "
                     f"{a['truncated']} | {a['runs_with_think_content']} |")
    lines += ["", f"Direct mode produced no <think> content: **{res['direct_mode_think_free']}**", "",
              "One question only: this checks the mechanics and the cost of each mode, not accuracy."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if res["direct_mode_think_free"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
