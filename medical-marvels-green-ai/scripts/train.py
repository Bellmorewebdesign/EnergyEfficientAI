#!/usr/bin/env python3
"""Step 2 — LoRA fine-tune the base model on prepared MedQuAD (training PC, RTX 3080).

    python scripts/train.py --config configs/finetune_qwen05b_medquad.json

Quick sanity run before the full job (a few minutes):
    python scripts/train.py --config configs/finetune_qwen05b_medquad.json --max-steps 30 --max-train 500

Outputs in <output_dir> (default runs/qwen05b-medquad-lora/):
    adapter/                 LoRA weights + tokenizer
    training_summary.json    losses, params, device, TRAINING ENERGY (with label)
    training_log.jsonl       per-logging-step loss + cumulative energy
    finetune_config.json     exact config used

The base model is downloaded once on first run if not cached (allow_download);
the training loop itself runs with outbound network blocked.
Not clinically validated.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medipredict.config import load_config, load_json  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/finetune_qwen05b_medquad.json")
    ap.add_argument("--pipeline-config", default="configs/default.json", help="measurement settings")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args(argv)

    ft = load_json(args.config)
    if args.max_steps is not None:
        ft["training"]["max_steps"] = args.max_steps
    if args.max_train is not None:
        ft["data"]["max_train_examples"] = args.max_train
    if args.output_dir:
        ft["output_dir"] = args.output_dir

    from medipredict.finetune.trainer import train

    summary = train(ft, load_config(args.pipeline_config)["measurement"])
    e = summary["training_energy"]
    print(json.dumps({k: summary[k] for k in ("device", "trainable_params", "train_examples", "eval_metrics")}, indent=2, default=str))
    kwh = "n/a" if e["energy_kwh"] is None else f"{e['energy_kwh']:.4f} kWh"
    print(f"Training energy: {kwh} [{e['energy_label']}: {e['energy_method']}], wall {e['wall_s']:.0f} s")
    print(f"Adapter: {summary['adapter_dir']}  ->  next: python scripts/merge_adapter.py --config {args.config}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
