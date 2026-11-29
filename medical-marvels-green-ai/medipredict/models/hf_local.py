"""Optional real backend: one small open-weight model via Hugging Face transformers.

* Runs locally. Loading uses ``local_files_only=True`` by default, so weights
  must already be on disk (see README: one-time download step). Inference never
  contacts a remote service.
* No training or fine-tuning: the model is put in eval mode under no_grad.
* Precision support is detected, not assumed:
    fp32  – always (CPU/GPU)
    bf16  – CPU and CUDA (speed on CPU depends on hardware support)
    fp16  – CUDA only
    int8  – CPU: torch dynamic quantization of nn.Linear;
            CUDA: bitsandbytes 8-bit if installed
    int4  – CUDA + bitsandbytes only
"""

from __future__ import annotations

import importlib.util
import os

from .base import GenerationOutput, LocalModel

SYSTEM_PROMPT = (
    "You are an educational assistant in a research prototype. You do not diagnose or "
    "prescribe. Reply in the form 'Reasoning: <brief reasoning> Answer: <concise answer>'. "
    "For anything potentially urgent, advise contacting a qualified clinician or emergency services."
)


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


class HFLocalModel(LocalModel):
    def __init__(self, cfg: dict):
        if not (_has("torch") and _has("transformers")):
            raise ImportError(
                "The 'hf' backend needs torch and transformers. Install with: "
                "pip install -r requirements-hf.txt"
            )
        import torch  # noqa: F401  (import check)

        self.cfg = cfg
        self.model_id = cfg["model_id"]
        self.name = f"hf:{self.model_id}"
        self.local_files_only = bool(cfg.get("local_files_only", True))
        if self.local_files_only:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        self.device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(int(cfg.get("seed", 0)))
        torch.set_num_threads(int(cfg.get("num_threads", os.cpu_count() or 1)))

        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, local_files_only=self.local_files_only)
        self._cache: dict = {}
        self._precision = None
        self.model = None
        self.set_precision(cfg.get("initial_precision", "fp32"))

    def supported_precisions(self) -> tuple[str, ...]:
        import torch

        sup = ["fp32", "bf16"]
        if self.device == "cuda":
            sup.append("fp16")
            if _has("bitsandbytes"):
                sup += ["int8", "int4"]
        elif "qnnpack" in torch.backends.quantized.supported_engines or "fbgemm" in torch.backends.quantized.supported_engines:
            sup.append("int8")
        return tuple(sup)

    def set_precision(self, precision: str) -> None:
        if precision == self._precision:
            return
        if precision not in self.supported_precisions():
            raise ValueError(f"{precision} not supported on {self.device}")
        if not self.cfg.get("cache_all_precisions", False):
            self._cache.clear()  # keep memory minimal: only one copy resident
        if precision not in self._cache:
            self._cache[precision] = self._load(precision)
        self.model = self._cache[precision]
        self._precision = precision

    def _load(self, precision: str):
        import torch
        from transformers import AutoModelForCausalLM

        kwargs = {"local_files_only": self.local_files_only}
        if precision in ("int8", "int4") and self.device == "cuda":
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=precision == "int8", load_in_4bit=precision == "int4"
            )
            kwargs["device_map"] = "cuda"
            model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
        else:
            dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16, "int8": torch.float32}[precision]
            model = AutoModelForCausalLM.from_pretrained(self.model_id, torch_dtype=dtype, **kwargs).to(self.device)
            if precision == "int8":  # CPU dynamic quantization of Linear layers
                model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        model.eval()
        return model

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

    def generate(self, prompt: str, max_new_tokens: int, reasoning_budget: int) -> GenerationOutput:
        import torch

        user = f"{prompt}\n\n(Keep your reasoning under about {max(reasoning_budget // 2, 16)} words.)"
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        if getattr(self.tokenizer, "chat_template", None):
            ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
        else:
            ids = self.tokenizer(SYSTEM_PROMPT + "\n\n" + user + "\n", return_tensors="pt").input_ids
        ids = ids.to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,  # greedy => reproducible
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        new = out[0, ids.shape[1]:]
        n_new = int(new.shape[0])
        eos = self.tokenizer.eos_token_id
        ended = n_new > 0 and eos is not None and int(new[-1]) == eos
        finish = "length" if (n_new >= max_new_tokens and not ended) else "stop"
        return GenerationOutput(
            text=self.tokenizer.decode(new, skip_special_tokens=True).strip(),
            prompt_tokens=int(ids.shape[1]),
            generated_tokens=n_new,
            finish_reason=finish,
            precision=self._precision,
        )
