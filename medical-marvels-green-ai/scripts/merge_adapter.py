#!/usr/bin/env python3
"""Step 3 — merge the LoRA adapter into the base model -> standalone local model folder.

    python scripts/merge_adapter.py --config configs/finetune_qwen05b_medquad.json

The merged folder (default models/medipredict-qwen2.5-0.5b-medquad) is what
configs/hf_medipredict_ft.json deploys. Merging removes adapter overhead at
inference and lets every precision (bf16/fp16/int8/int4) load it directly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medipredict.config import load_json  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/finetune_qwen05b_medquad.json")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--adapter", default=None, help="default: <output_dir>/adapter")
    ap.add_argument("--out", default=None, help="default: merged_model_dir from config")
    args = ap.parse_args(argv)

    ft = load_json(args.config)
    from medipredict.finetune.trainer import merge_adapter

    out = merge_adapter(
        ft["model"]["base_model"],
        args.adapter or str(Path(ft["output_dir"]) / "adapter"),
        args.out or ft["merged_model_dir"],
        dtype=args.dtype,
        allow_download=bool(ft["model"].get("allow_download", False)),
    )
    print(f"Merged model written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
