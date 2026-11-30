#!/usr/bin/env python3
"""Measure real GPU memory for a fine-tuning config BEFORE claiming it fits.

    ollama stop qwen3:8b            # free the GPU first
    python scripts/gpu_memory_probe.py --config configs/finetune_qwen3_8b_qlora.json

Loads the model exactly as training would, then trains a few steps on the
LONGEST prepared examples only (worst case), and reports:
  * free VRAM before loading (and what else holds the GPU, via nvidia-smi),
  * torch peak allocated / reserved during training,
  * headroom vs the card's total.
Writes runs/memory_probe/memory_probe.json. Nothing is kept from the probe run.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medipredict.config import load_config, load_json, resolve_path  # noqa: E402


def gpu_processes() -> str:
    if not shutil.which("nvidia-smi"):
        return "nvidia-smi not found"
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    return out or "(no compute processes)"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/finetune_qwen3_8b_qlora.json")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--examples", type=int, default=32, help="longest N training examples")
    ap.add_argument("--seq-len", type=int, default=None, help="override max_seq_len to test")
    args = ap.parse_args(argv)

    import torch

    if not torch.cuda.is_available():
        print("No CUDA GPU visible to PyTorch: a memory probe is meaningless on CPU.")
        return 2
    print("GPU processes before loading:\n" + gpu_processes())
    ft = copy.deepcopy(load_json(args.config))
    ft["output_dir"] = "runs/memory_probe"
    t = ft["training"]
    t.update(max_steps=args.steps, longest_first=True, probe_examples=args.examples, logging_steps=1,
             eval_steps=10**9, skip_final_eval=True, min_free_vram_mib=0)
    ft["data"]["max_val_examples"] = 2
    if args.seq_len:
        t["max_seq_len"] = args.seq_len

    from medipredict.finetune.trainer import train

    s = train(ft, load_config()["measurement"])
    total = s["vram_before_load"]["total_mib"]
    peak = s["peak_vram_during_training"]
    report = {
        "config": args.config, "gpu": s["device"], "vram_total_mib": total,
        "vram_free_before_load_mib": s["vram_before_load"]["free_mib"],
        "peak_allocated_mib": peak["max_allocated_mib"], "peak_reserved_mib": peak["max_reserved_mib"],
        "headroom_vs_total_mib": total - peak["max_reserved_mib"],
        "longest_sequence_tokens_tested": s["longest_train_sequence_tokens"],
        "batch_size": s["per_device_batch_size"], "max_seq_len": s["max_seq_len"],
        "gradient_checkpointing": s["gradient_checkpointing"], "optim": s["optim"],
        "qlora_4bit": s["qlora_4bit"], "steps": args.steps,
        "note": "Peak is PyTorch's own accounting; the CUDA context and other processes add to it. "
                "If headroom is under ~500 MiB, lower max_seq_len or LoRA rank before the real run.",
    }
    out = resolve_path("runs/memory_probe/memory_probe.json")
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    shutil.rmtree(resolve_path("runs/memory_probe/checkpoints"), ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
