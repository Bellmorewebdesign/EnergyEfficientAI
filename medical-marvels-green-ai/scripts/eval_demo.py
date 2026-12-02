#!/usr/bin/env python3
"""Evaluate models on the demo eval set the way the live demo asks them, then apply the gate.

    # 1. answers (GPU busy; the demo is unavailable meanwhile). Resumable.
    python scripts/eval_demo.py run --name baseline --models qwen3:8b medipredict-qwen3-8b-medquad-v2 --repeats 2
    # 2. grade with the local judge (qwen3:14b by default). Resumable.
    python scripts/eval_demo.py judge --name baseline
    # 3. report + gate (candidate vs base)
    python scripts/eval_demo.py report --name baseline --base qwen3:8b --candidates medipredict-qwen3-8b-medquad-v2
    # blind sheet for team grading (model and mode hidden)
    python scripts/eval_demo.py sheet --name baseline --n 40

Output: results/eval/<name>/ (answers.jsonl, judgments.jsonl, summary.json, report.md).
Smoke test first: add --limit 5 to `run`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from medipredict.thinking import demo_eval as E  # noqa: E402
from medipredict.thinking.ollama import OllamaClient  # noqa: E402


def unload_all(base_url: str) -> None:
    """Unload every model Ollama has in memory, so the next one has the whole GPU."""
    import urllib.request
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/api/ps", timeout=10) as r:
            loaded = [m.get("name") or m.get("model") for m in json.loads(r.read()).get("models", [])]
        for name in loaded:
            body = json.dumps({"model": name, "keep_alive": 0}).encode()
            urllib.request.urlopen(urllib.request.Request(base_url.rstrip("/") + "/api/generate", data=body,
                                                          headers={"Content-Type": "application/json"}), timeout=60).read()
            print(f"unloaded {name}")
    except Exception as ex:
        print(f"(could not unload models: {ex})")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["run", "judge", "report", "sheet"])
    ap.add_argument("--name", required=True, help="results/eval/<name>/")
    ap.add_argument("--eval", default=str(ROOT / "data/eval/demo_eval_v1.json"))
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--modes", default="direct,thinking,routed")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None, help="first N questions only (smoke test)")
    ap.add_argument("--no-energy", action="store_true", help="skip GPU energy (no NVIDIA GPU)")
    ap.add_argument("--judge-model", default="qwen3:14b")
    ap.add_argument("--judge-think", action="store_true", help="let the judge reason on every answer (slow)")
    ap.add_argument("--no-confirm", action="store_true",
                    help="skip re-checking flagged answers with the judge's reasoning mode")
    ap.add_argument("--base", default="qwen3:8b")
    ap.add_argument("--candidates", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args(argv)

    out = ROOT / "results" / "eval" / a.name
    out.mkdir(parents=True, exist_ok=True)
    items = E.load_eval(a.eval)
    if a.limit:
        items = items[: a.limit]
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update(name=a.name, eval=str(Path(a.eval).relative_to(ROOT)) if Path(a.eval).is_relative_to(ROOT) else a.eval)

    if a.phase == "run":
        if not a.models:
            ap.error("run needs --models")
        meter = None
        if not a.no_energy:
            from medipredict.thinking.gpu import GpuEnergyMeter
            meter = GpuEnergyMeter(0, ("nvml", "nvidia-smi"), 0.1)
            meta["energy_method"] = meter.method
        modes = [m for m in a.modes.split(",") if m]
        meta.update(models=sorted(set(meta.get("models", [])) | set(a.models)), modes=modes, repeats=a.repeats)
        meta_path.write_text(json.dumps(meta, indent=2))
        unload_all(a.ollama)
        try:
            E.run_answers(items, a.models, modes, a.repeats, out, OllamaClient(a.ollama), meter)
        except E.TooManyErrors as ex:
            print(f"STOPPED: {ex}")
            return 1
    elif a.phase == "judge":
        unload_all(a.ollama)   # free the GPU for the judge model
        meta.update(judge=a.judge_model + (" (thinking)" if a.judge_think else
                                           "" if a.no_confirm else ", flagged answers re-checked with thinking"))
        meta_path.write_text(json.dumps(meta, indent=2))
        confirm = None if (a.no_confirm or a.judge_think) else (
            lambda msgs: E.ollama_judge(a.ollama, a.judge_model, msgs, True))
        E.run_judge(items, out, lambda msgs: E.ollama_judge(a.ollama, a.judge_model, msgs, a.judge_think),
                    meta["judge"], confirm_fn=confirm)
    elif a.phase == "report":
        res = E.write_report(items, out, a.base, a.candidates, meta)
        print((out / "report.md").read_text())
        for g in res["gates"]:
            print(f"GATE {g['candidate']}: {'PASS' if g['passes'] else 'NOT PASSED'}")
    else:
        sheet, key = E.export_sheet(out, a.n)
        print(f"wrote {sheet} (give this to graders) and {key} (keep closed until grading is done)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
