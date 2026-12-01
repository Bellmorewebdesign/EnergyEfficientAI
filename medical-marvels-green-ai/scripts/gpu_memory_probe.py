#!/usr/bin/env python3
"""Measure real GPU memory for a fine-tuning config BEFORE claiming it fits.

    ollama stop qwen3:8b            # free the GPU first
    python scripts/gpu_memory_probe.py --config configs/finetune_qwen3_8b_qlora.json

Loads the model exactly as training would (same config, same prepared data),
then runs a few COMPLETE optimizer steps (all gradient-accumulation micro-batches
plus the paged 8-bit AdamW step) on the LONGEST prepared examples only, and reports:
  * what else holds the GPU before loading (nvidia-smi),
  * the large tensors peft's helper would have upcast to fp32 (avoided now),
  * VRAM after load / preparation / LoRA, and after each optimizer step,
  * peak allocated / reserved through the first complete optimizer step,
  * that only the LoRA adapters are trainable (fp32), base frozen, embeddings in bf16,
  * that every adapter gets a finite gradient: lora_B nonzero every step, and
    lora_A nonzero wherever its lora_B is already nonzero (B starts at zero, so
    after step 1 every A is checked).
Probe-only differences from the real run: no LR warmup (so step 1 actually
updates lora_B) and no evaluation. Exit code 1 if any check fails.
Writes runs/memory_probe/memory_probe.json; checkpoints are deleted.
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
    ap.add_argument("--steps", type=int, default=3, help="complete optimizer steps (>= 2 so every lora_A is checked)")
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
             eval_steps=10**9, skip_final_eval=True, min_free_vram_mib=0, warmup_ratio=0.0)
    ft["data"]["max_val_examples"] = 2
    if args.seq_len:
        t["max_seq_len"] = args.seq_len

    from medipredict.finetune.trainer import train

    s = train(ft, load_config()["measurement"])
    stages = {v["stage"]: v for v in s["vram_stages"]}
    step1 = stages.get("after_optimizer_step_1", {})
    g = s["gradient_checks"]
    report = {
        "config": args.config, "gpu": s["device"],
        "vram_free_before_load_mib": s["vram_before_load"]["free_mib"],
        "vram_total_mib": s["vram_before_load"]["total_mib"],
        "largest_upcast_avoided": (s["kbit_preparation"] or {}).get("largest_upcast_avoided"),
        "peft_would_have_upcast_to_fp32": (s["kbit_preparation"] or {}).get("peft_would_upcast_to_fp32"),
        "vram_stages": s["vram_stages"],
        "peak_through_first_complete_optimizer_step": {
            "peak_allocated_gib": step1.get("peak_allocated_gib"), "peak_reserved_gib": step1.get("peak_reserved_gib"),
            "device_used_gib_after_step": step1.get("device_used_gib"),
            "note": "peak_* = PyTorch allocator since train start, incl. forward, backward and the optimizer "
                    "step for all accumulation micro-batches. device_used includes CUDA context and other processes.",
        },
        "peak_whole_probe": s["peak_vram_during_training"],
        "lora_check": s["lora_check"],
        "gradient_checks": g,
        "longest_sequence_tokens_tested": s["longest_train_sequence_tokens"],
        "batch_size": s["per_device_batch_size"], "max_seq_len": s["max_seq_len"],
        "gradient_accumulation_steps": t["gradient_accumulation_steps"],
        "gradient_checkpointing": s["gradient_checkpointing"], "optim": s["optim"], "qlora_4bit": s["qlora_4bit"],
        "optimizer_steps": args.steps,
        "passed": bool(g["all_ok"]) and g["optimizer_steps_checked"] >= 2 and bool(g["last"])
                  and g["last"]["lora_A_checked"] == g["last"]["lora_A_total"],
    }
    out = resolve_path("runs/memory_probe/memory_probe.json")
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    shutil.rmtree(resolve_path("runs/memory_probe/checkpoints"), ignore_errors=True)
    shutil.rmtree(resolve_path("runs/memory_probe/adapter"), ignore_errors=True)
    print("\nPROBE " + ("PASSED" if report["passed"] else "FAILED") +
          f": peak allocated {step1.get('peak_allocated_gib')} GiB / reserved {step1.get('peak_reserved_gib')} GiB "
          f"through optimizer step 1; device used {step1.get('device_used_gib')} of {step1.get('device_total_gib')} GiB")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
