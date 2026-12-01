#!/usr/bin/env python3
"""Side-by-side answers from several Ollama models, exactly as the live demo would ask them.

Each question goes through the demo router (medipredict/thinking/demo_router.py) and the bridge's
own request builder (server/bridge.py: build_payload), so mode, system prompt, length limit and
the opening-question cleanup all match the website. Writes a Markdown report to read and compare.

    python scripts/demo_quality_check.py --models medipredict-qwen3-8b-medquad-v2 medipredict-qwen3-8b-medquad-4k qwen3:8b

Run it while nothing else uses the GPU. Timings are single runs, for a feel only; answer
quality here is judged by reading, not scored.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import types
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "server"))

from medipredict.thinking.demo_router import LeadQuestionStripper, route_chat  # noqa: E402
from medipredict.thinking.ollama import ThinkStripper  # noqa: E402
import bridge  # noqa: E402

# (conversation so far, newest question last). Includes the questions that went wrong on 1 Dec.
CONVERSATIONS = [
    ["What is hypertension?"],
    ["What is hypertension?", "What are its common symptoms?"],
    ["Compare the warning signs of a stroke and a heart attack."],
    ["Compare the warning signs of a stroke and a heart attack.", "make your response long"],
    ["What is the difference between type 1 and type 2 diabetes?"],
    ["Why does insulin lower blood sugar?"],
    ["How does aspirin help prevent heart attacks?"],
    ["What is anemia?"],
    ["List the common side effects of ibuprofen."],
    ["Explain how vaccines train the immune system, in detail."],
]


def ask(model: str, convo: list[str], ollama: str, keep_alive: str, previous: dict) -> dict:
    msgs = []
    for i, q in enumerate(convo):
        msgs.append({"role": "user", "content": q})
        if i < len(convo) - 1:
            msgs.append({"role": "assistant", "content": previous.get(tuple(convo[: i + 1]), "")})
    opts = types.SimpleNamespace(model=model, modes="route", router="demo", keep_alive=keep_alive)
    route = bridge.choose_route(msgs, opts)
    payload = bridge.build_payload(msgs, route, opts)
    req = urllib.request.Request(ollama.rstrip("/") + "/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0, first, text, thinking_chars, tokens = time.monotonic(), None, "", 0, None
    strip, lead = ThinkStripper(), LeadQuestionStripper()
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            if not line.strip():
                continue
            c = json.loads(line)
            m = c.get("message") or {}
            thinking_chars += len(m.get("thinking") or "")
            out = lead.feed(strip.feed(m.get("content") or ""))
            if out and first is None:
                first = time.monotonic() - t0
            text += out
            if c.get("done"):
                tokens = c.get("eval_count")
                break
    text += lead.feed(strip.flush()) + lead.flush()
    return {"mode": route["mode"], "reason": route["reason"], "answer": text.strip(), "tokens": tokens,
            "first_s": first, "total_s": time.monotonic() - t0, "thinking_chars": thinking_chars}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    ap.add_argument("--keep-alive", default="5m")
    ap.add_argument("--out", default=None, help="Markdown report path (default runs/demo-quality-<time>.md)")
    args = ap.parse_args(argv)

    out = Path(args.out or ROOT / "runs" / f"demo-quality-{datetime.now():%Y%m%d-%H%M}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, list[dict]] = {}
    for model in args.models:
        print(f"== {model}", flush=True)
        prev: dict = {}
        rows = []
        for convo in CONVERSATIONS:
            r = ask(model, convo, args.ollama, args.keep_alive, prev)
            prev[tuple(convo)] = r["answer"]
            rows.append(r)
            print(f"  [{r['mode']:8}] {r['total_s']:5.1f}s {convo[-1][:60]}", flush=True)
        results[model] = rows
        (out.with_suffix(".json")).write_text(json.dumps(results, indent=2))

    lines = [f"# Demo answer check, {datetime.now():%Y-%m-%d %H:%M}", "",
             "Same questions, same router, prompt and limits as the live demo. Single runs; read and compare.", "",
             "| Model | Median total (s) | Median words |", "|---|---|---|"]
    for model, rows in results.items():
        tot = sorted(r["total_s"] for r in rows)
        words = sorted(len(r["answer"].split()) for r in rows)
        lines.append(f"| `{model}` | {tot[len(tot) // 2]:.1f} | {words[len(words) // 2]} |")
    for i, convo in enumerate(CONVERSATIONS):
        lines += ["", f"## {i + 1}. " + " → ".join(convo)]
        for model, rows in results.items():
            r = rows[i]
            first = f"{r['first_s']:.1f}" if r["first_s"] is not None else "n/a"
            lines += ["", f"**`{model}`** · {r['mode']} · first word {first} s · total {r['total_s']:.1f} s · "
                          f"{r['tokens']} tokens", "", r["answer"] or "_(empty)_"]
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
