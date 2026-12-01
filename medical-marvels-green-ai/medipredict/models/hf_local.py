"""Real backend: one small open-weight model via Hugging Face transformers.

* Runs locally. Loading uses ``local_files_only=True`` by default, so weights
  must already be on disk (base model downloaded once, or the merged
  fine-tuned model written by scripts/merge_adapter.py). Inference never
  contacts a remote service.
* ``model_id`` may be a hub id already in the local cache or a local folder
  (relative paths resolve against the project root).
* ``adapter_path`` (optional) applies a LoRA adapter on top of the base model
  without merging; prefer the merged model for deployment (no adapter overhead).
* Precision support is detected, not assumed:
    fp32  – always (CPU/GPU)
    bf16  – CPU and CUDA (RTX 30xx/Ampere and newer run it natively)
    fp16  – CUDA only
    int8  – CPU: torch dynamic quantization of nn.Linear;
            CUDA: bitsandbytes 8-bit if installed
    int4  – CUDA + bitsandbytes (NF4) only
"""

from __future__ import annotations

import importlib.util
import os

from ..config import resolve_path
from ..prompting import build_messages, plain_prompt
from .base import GenerationOutput, LocalModel


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _resolve_model_ref(ref: str) -> str:
    """Return a local path if ``ref`` names an existing folder, else the hub id."""
    p = resolve_path(ref)
    return str(p) if p.exists() else ref


class HFLocalModel(LocalModel):
    def __init__(self, cfg: dict):
        if not (_has("torch") and _has("transformers")):
            raise ImportError(
                "The 'hf' backend needs torch and transformers. Install with: "
                "pip install -r requirements-hf.txt"
            )
        import torch

        self.cfg = cfg
        self.model_ref = _resolve_model_ref(cfg["model_id"])
        self.adapter_path = cfg.get("adapter_path")
        if self.adapter_path:
            self.adapter_path = str(resolve_path(self.adapter_path))
        self.name = f"hf:{cfg['model_id']}" + (f"+lora:{cfg['adapter_path']}" if self.adapter_path else "")
        self.local_files_only = bool(cfg.get("local_files_only", True))
        if self.local_files_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        self.device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(int(cfg.get("seed", 0)))
        if self.device == "cpu":
            torch.set_num_threads(int(cfg.get("num_threads") or os.cpu_count() or 1))

        from transformers import AutoTokenizer

        tok_ref = self.adapter_path if self.adapter_path and os.path.exists(
            os.path.join(self.adapter_path, "tokenizer_config.json")) else self.model_ref
        self.tokenizer = AutoTokenizer.from_pretrained(tok_ref, local_files_only=self.local_files_only)
        self._cache: dict = {}
        self._precision = None
        self.model = None
        self.set_precision(cfg.get("initial_precision", "fp32"))

    def describe(self) -> dict:
        d = super().describe()
        d.update({"device": self.device, "model_ref": self.model_ref, "adapter_path": self.adapter_path})
        if self.device == "cuda":
            import torch

            d["gpu"] = torch.cuda.get_device_name(0)
        return d

    def supported_precisions(self) -> tuple[str, ...]:
        import torch

        sup = ["fp32", "bf16"]
        if self.device == "cuda":
            sup.append("fp16")
            if _has("bitsandbytes"):
                sup += ["int8", "int4"]
        elif any(e in torch.backends.quantized.supported_engines for e in ("fbgemm", "qnnpack", "x86")):
            sup.append("int8")
        return tuple(sup)

    def set_precision(self, precision: str) -> None:
        if precision == self._precision:
            return
        if precision not in self.supported_precisions():
            raise ValueError(f"{precision} not supported on {self.device}")
        if not self.cfg.get("cache_all_precisions", False):
            self._cache.clear()  # keep memory minimal: only one copy resident
            self.model = None
            self._empty_cuda_cache()
        if precision not in self._cache:
            self._cache[precision] = self._load(precision)
        self.model = self._cache[precision]
        self._precision = precision

    def _empty_cuda_cache(self) -> None:
        if self.device == "cuda":
            import gc

            import torch

            gc.collect()
            torch.cuda.empty_cache()

    def _load(self, precision: str):
        import torch
        from transformers import AutoModelForCausalLM

        kwargs = {"local_files_only": self.local_files_only}
        if precision in ("int8", "int4") and self.device == "cuda":
            from transformers import BitsAndBytesConfig

            if precision == "int8":
                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            else:
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
            kwargs["device_map"] = {"": 0}
            model = AutoModelForCausalLM.from_pretrained(self.model_ref, **kwargs)
            model = self._maybe_adapter(model, merge=False)
        else:
            dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16, "int8": torch.float32}[precision]
            model = AutoModelForCausalLM.from_pretrained(self.model_ref, dtype=dtype, **kwargs)
            model = self._maybe_adapter(model, merge=True).to(self.device)
            if precision == "int8":  # CPU dynamic quantization of Linear layers
                model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        model.eval()
        return model

    def _maybe_adapter(self, model, merge: bool):
        if not self.adapter_path:
            return model
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, self.adapter_path)
        return model.merge_and_unload() if merge else model

    def weights_bytes(self) -> int:
        total = 0
        for t in list(self.model.parameters()) + list(self.model.buffers()):
            total += t.numel() * t.element_size()
        if self._precision == "int8" and self.device == "cpu":
            # Dynamically-quantized Linear weights are packed params, not parameters.
            import torch

            for m in self.model.modules():
                if isinstance(m, torch.ao.nn.quantized.dynamic.Linear):
                    w = m.weight()
                    total += w.numel() * w.element_size()
        return int(total)

    def encode(self, prompt: str, budget: int):
        if getattr(self.tokenizer, "chat_template", None):
            enc = self.tokenizer.apply_chat_template(
                build_messages(prompt, budget), add_generation_prompt=True, return_tensors="pt", return_dict=True)
            return enc["input_ids"]
        return self.tokenizer(plain_prompt(prompt, budget), return_tensors="pt").input_ids

    def generate(self, prompt: str, max_new_tokens: int, reasoning_budget: int) -> GenerationOutput:
        import torch

        ids = self.encode(prompt, reasoning_budget).to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,  # greedy => reproducible
                pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id,
            )
        if self.device == "cuda":
            torch.cuda.synchronize()  # make sure GPU work finishes inside the measured block
        new = out[0, ids.shape[1]:]
        n_new = int(new.shape[0])
        eos_ids = self.tokenizer.eos_token_id
        eos_set = set(eos_ids if isinstance(eos_ids, list) else [eos_ids]) - {None}
        gen_cfg_eos = getattr(self.model.generation_config, "eos_token_id", None)
        if gen_cfg_eos is not None:
            eos_set |= set(gen_cfg_eos if isinstance(gen_cfg_eos, list) else [gen_cfg_eos])
        ended = n_new > 0 and int(new[-1]) in eos_set
        finish = "length" if (n_new >= max_new_tokens and not ended) else "stop"
        return GenerationOutput(
            text=self.tokenizer.decode(new, skip_special_tokens=True).strip(),
            prompt_tokens=int(ids.shape[1]),
            generated_tokens=n_new,
            finish_reason=finish,
            precision=self._precision,
        )
