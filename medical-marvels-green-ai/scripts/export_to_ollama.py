#!/usr/bin/env python3
"""Export the fine-tuned adapter as a NEW Ollama model; the original qwen3:8b is untouched.

    python scripts/export_to_ollama.py --config configs/finetune_qwen3_8b_qlora.json --llama-cpp ~/llama.cpp

Steps (each printed before it runs; --dry-run prints only):
  1. merge LoRA into the bf16 base on CPU (~17 GB free RAM, ~16 GB disk)
  2. llama.cpp convert_hf_to_gguf.py  -> <name>-bf16.gguf   (~16 GB disk)
  3. llama.cpp llama-quantize         -> <name>-Q4_K_M.gguf (~5 GB; same quant
     type as Ollama's qwen3:8b so base vs tuned compares like with like)
  4. Modelfile = `ollama show qwen3:8b --modelfile` with only the FROM line
     replaced: same chat TEMPLATE (needed for the `think` field), same PARAMETERs
  5. ollama create <new name>; then verify it reports the 'thinking' capability
     and that qwen3:8b is still present.
Use --keep-intermediate to keep the merged folder and bf16 GGUF (deleted by default).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from medipredict.config import load_json, resolve_path  # noqa: E402


def build_modelfile(base_modelfile: str, gguf_path: str) -> str:
    """Replace the single FROM line; keep TEMPLATE / PARAMETER / LICENSE exactly."""
    out, n_from = [], 0
    for line in base_modelfile.splitlines():
        if line.startswith("FROM "):
            n_from += 1
            out.append(f"FROM {gguf_path}")
        elif line.startswith("ADAPTER "):
            continue
        else:
            out.append(line)
    if n_from != 1:
        raise ValueError(f"expected exactly one FROM line in the base Modelfile, found {n_from}")
    text = "\n".join(out) + "\n"
    if "TEMPLATE" not in text:
        raise ValueError("base Modelfile has no TEMPLATE; the think field would not work")
    return text


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                   "special_tokens_map.json", "added_tokens.json")


def restore_base_tokenizer(base_model: str, merged: Path, allow_download: bool) -> list[str]:
    """Copy the base model's own tokenizer files into the merged folder.

    LoRA training doesn't change the tokenizer, but transformers 5.x saves tokenizer_config.json
    in a newer layout (extra_special_tokens as a list) that llama.cpp's converter, pinned to an
    older transformers, can't read. The base files are identical in content and convert cleanly.
    """
    from huggingface_hub import snapshot_download

    src = Path(snapshot_download(base_model, allow_patterns=list(TOKENIZER_FILES),
                                 local_files_only=not allow_download))
    copied = []
    for f in TOKENIZER_FILES:
        if (src / f).exists():
            shutil.copyfile(src / f, merged / f)
            copied.append(f)
    if "tokenizer.json" not in copied:
        raise FileNotFoundError(f"no tokenizer.json for {base_model} in {src}")
    return copied


def run(cmd: list[str], dry: bool) -> None:
    print("$ " + " ".join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True)


def ollama_show(name: str, url: str) -> dict:
    req = urllib.request.Request(url + "/api/show", data=json.dumps({"model": name}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/finetune_qwen3_8b_qlora.json")
    ap.add_argument("--llama-cpp", required=True, help="path to a built llama.cpp checkout")
    ap.add_argument("--adapter", default=None, help="default: <output_dir>/adapter")
    ap.add_argument("--name", default=None, help="new Ollama model name (default from config)")
    ap.add_argument("--convert-python", default=sys.executable,
                    help="Python for convert_hf_to_gguf.py (use llama.cpp's own venv so its pinned "
                         "requirements don't change the training environment)")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--skip-merge", action="store_true")
    ap.add_argument("--keep-intermediate", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    ft = load_json(args.config)
    o = ft["ollama"]
    name = args.name or o["new_model"]
    base_ollama = o["base_model"]
    if name == base_ollama:
        ap.error("new model name must differ from the base model so the original stays available")
    lcpp = Path(args.llama_cpp).expanduser()
    convert = lcpp / "convert_hf_to_gguf.py"
    quant = next((p for p in (lcpp / "build/bin/llama-quantize", lcpp / "llama-quantize") if p.exists()),
                 lcpp / "build/bin/llama-quantize")
    if not args.dry_run:
        for p in (convert, quant):
            if not p.exists():
                print(f"Missing {p}. Build llama.cpp first (see QWEN3_ROUTING.md).")
                return 2
        if not shutil.which("ollama"):
            print("ollama not found on PATH")
            return 2

    merged = resolve_path(ft["merged_model_dir"])
    gdir = resolve_path(o["gguf_dir"])
    gdir.mkdir(parents=True, exist_ok=True)
    bf16 = gdir / f"{name}-bf16.gguf"
    q = gdir / f"{name}-{o['quantization']}.gguf"

    if not args.skip_merge:
        print(f"[1/5] merging adapter into {ft['model']['base_model']} -> {merged}")
        if not args.dry_run:
            from medipredict.finetune.trainer import merge_adapter

            merge_adapter(ft["model"]["base_model"], args.adapter or str(Path(ft["output_dir"]) / "adapter"),
                          str(merged), dtype="bf16", allow_download=bool(ft["model"].get("allow_download")))
    print(f"[2/5] restoring {ft['model']['base_model']} tokenizer files, then converting to GGUF")
    if not args.dry_run:
        print("copied:", ", ".join(restore_base_tokenizer(ft["model"]["base_model"], merged,
                                                           bool(ft["model"].get("allow_download")))))
    run([args.convert_python, str(convert), str(merged), "--outfile", str(bf16), "--outtype", "bf16"], args.dry_run)
    print("[3/5] quantizing")
    run([str(quant), str(bf16), str(q), o["quantization"]], args.dry_run)

    print(f"[4/5] Modelfile from `ollama show {base_ollama} --modelfile`")
    if args.dry_run:
        print(f"(would replace FROM with {q})")
    else:
        base_mf = subprocess.run(["ollama", "show", base_ollama, "--modelfile"], capture_output=True, text=True,
                                 check=True).stdout
        mf = gdir / f"Modelfile.{name}"
        mf.write_text(build_modelfile(base_mf, str(q)))
        print(f"wrote {mf}")
    print("[5/5] creating Ollama model")
    run(["ollama", "create", name, "-f", str(gdir / f"Modelfile.{name}")], args.dry_run)

    if not args.dry_run:
        caps_new = ollama_show(name, args.ollama_url).get("capabilities")
        caps_base = ollama_show(base_ollama, args.ollama_url).get("capabilities")
        print(f"{name} capabilities: {caps_new}")
        print(f"{base_ollama} still present, capabilities: {caps_base}")
        if caps_new is not None and "thinking" not in caps_new:
            print("WARNING: the new model does not report 'thinking'; the think field will be rejected.")
            return 1
        if not args.keep_intermediate:
            bf16.unlink(missing_ok=True)
            shutil.rmtree(merged, ignore_errors=True)
            print("removed merged folder and bf16 GGUF (use --keep-intermediate to keep them)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
