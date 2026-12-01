#!/usr/bin/env python3
"""MediPredict-AI inference script — run one query through the full pipeline locally.

Examples:
    python scripts/infer.py "What are the warning signs of a stroke?"
    python scripts/infer.py --mode fixed --precision int8 "Which organ produces insulin?"
    python scripts/infer.py --config configs/hf_qwen05b.json --verify "Explain how vaccines work."
    python scripts/infer.py --json "Is it bad?"
    python scripts/infer.py --config configs/hf_qwen3_8b_adapter.json --adapter runs/qwen3-smoke/adapter \
        --think-mode auto "Explain why loop diuretics can cause low potassium levels."

All processing is local; outbound network connections are blocked while the
pipeline runs. Output is NOT clinically validated.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medipredict import DISCLAIMER  # noqa: E402
from medipredict.config import load_config  # noqa: E402
from medipredict.pipeline import Pipeline  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt")
    ap.add_argument("--config", default="configs/default.json")
    ap.add_argument("--mode", choices=["fixed", "adaptive"], default="adaptive")
    ap.add_argument("--precision", default=None, help="fp32|bf16|fp16|int8|int4 (default: standard)")
    ap.add_argument("--verify", action="store_true", help="verify all outputs (high-risk always verified)")
    ap.add_argument("--adapter", default=None, help="override the hf adapter_path (e.g. runs/qwen3-smoke/adapter)")
    ap.add_argument("--think-mode", choices=["auto", "direct", "thinking"], default="auto",
                    help="Qwen3 models only: router decides (auto) or force a mode")
    ap.add_argument("--json", action="store_true", help="print the full structured result")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.adapter:
        cfg["model"]["hf"]["adapter_path"] = args.adapter
    pipe = Pipeline(cfg)
    res = pipe.run(args.prompt, args.mode, args.precision or cfg["precision"]["standard"], args.verify,
                   mode=args.think_mode)

    if args.json:
        print(json.dumps(res.to_dict(), indent=2, default=str))
        return 0

    m = res.measurement
    last = res.final_attempt
    energy = "n/a (unsupported)" if m.energy_j is None else f"{m.energy_j:.4f} J [{m.energy_label}: {m.energy_method}]"
    print(res.answer)
    print("\n--- diagnostics ---")
    print(f"model           : {pipe.model.name}")
    print(f"complexity      : {res.complexity.score:.3f} ({res.complexity.tier}{', near threshold' if res.complexity.near_threshold else ''})")
    print(f"risk            : {res.risk.level.value}, uncertain={res.risk.uncertain} {res.risk.matched_rules}")
    print(f"budget          : {res.budget.max_new_tokens} tokens ({res.budget.mode}/{res.budget.tier_used}) — {'; '.join(res.budget.reasons)}")
    print(f"precision       : requested {res.precision.requested}, used {res.precision.used} {res.precision.note}")
    if res.mode:
        print(f"thinking mode   : {res.mode} ({res.mode_reason}); router {res.router_s * 1e3:.3f} ms; "
              f"thinking tokens {last.thinking_tokens if last else 0}; think content {last.think_content if last else False}")
    print(f"attempts        : {len(res.attempts)}, outcome={res.outcome}")
    if last and last.verification:
        print(f"verification    : passed={last.verification.passed} failures={last.verification.failures} advisories={last.verification.advisories}")
    print(f"tokens          : prompt={last.prompt_tokens if last else 0} generated(total)={res.total_generated_tokens}")
    print(f"latency / cpu   : {m.latency_s:.4f} s / {m.cpu_time_s:.4f} s")
    print(f"energy          : {energy}")
    print(f"memory          : weights={pipe.model.weights_bytes()} B, peak traced={m.peak_traced_mem_bytes} B, rss={m.rss_bytes} B")
    print(f"\n{DISCLAIMER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
