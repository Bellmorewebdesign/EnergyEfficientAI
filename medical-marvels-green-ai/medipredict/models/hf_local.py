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
* Reasoning modes (Qwen3 and other templates with an ``enable_thinking`` switch):
    direct    – ``enable_thinking=False``: the template closes an empty thinking
                block in the prompt, so the model answers straight away
    thinking  – ``enable_thinking=True``: the model writes <think>...</think>
                first; that part is split off, counted, and never treated as
                the answer
  Models without the switch ignore the mode and report ``reasoning_mode="default"``.
* ``prompt_style``: "budget_hint" (v0.2 default: system prompt + word-budget hint) or
  "qwen3" (the v0.3 prompt from medipredict/thinking/prompts.py, which the Qwen3 QLoRA
  adapter is trained on). Use "qwen3" with Qwen3 adapters so inference sees the training
  prompt; both modes then get byte-identical messages and only enable_thinking differs.
"""

from __future__ import annotations

import importlib.util
import os

from ..config import resolve_path
from ..prompting import build_messages, plain_prompt
from .base import REASONING_MODES, GenerationOutput, LocalModel

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


def split_thinking(text: str) -> tuple[str, str]:
    """(thinking, answer) from decoded text. No closing tag => everything is thinking
    if the text opened a block (the answer was cut off), otherwise all answer."""
    if THINK_CLOSE in text:
        head, _, tail = text.partition(THINK_CLOSE)
        return head.replace(THINK_OPEN, "", 1).strip(), tail.strip()
    if text.lstrip().startswith(THINK_OPEN):
        return text.lstrip()[len(THINK_OPEN):].strip(), ""
    return "", text.strip()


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

    def supports_reasoning_modes(self) -> bool:
        tpl = getattr(self.tokenizer, "chat_template", None) or ""
        return "enable_thinking" in str(tpl)

    def describe(self) -> dict:
        d = super().describe()
        d.update({"device": self.device, "model_ref": self.model_ref, "adapter_path": self.adapter_path,
                  "reasoning_modes": list(REASONING_MODES) if self.supports_reasoning_modes() else []})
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

    def resolve_mode(self, reasoning_mode: str | None) -> str:
        if reasoning_mode not in (None, *REASONING_MODES):
            raise ValueError(f"unknown reasoning mode {reasoning_mode!r}")
        if not self.supports_reasoning_modes():
            return "default"
        return reasoning_mode or "thinking"   # Qwen3's own default is thinking

    def template_kwargs(self, mode: str) -> dict:
        return {} if mode == "default" else {"enable_thinking": mode == "thinking"}

    def messages(self, prompt: str, budget: int) -> list[dict]:
        if getattr(self, "cfg", {}).get("prompt_style", "budget_hint") == "qwen3":
            from ..thinking.prompts import messages_for

            return messages_for({"question": prompt})
        return build_messages(prompt, budget)

    def render_prompt(self, prompt: str, budget: int, reasoning_mode: str | None = None) -> str:
        """The exact prompt text the model sees (for checking the template)."""
        mode = self.resolve_mode(reasoning_mode)
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                self.messages(prompt, budget), add_generation_prompt=True, tokenize=False,
                **self.template_kwargs(mode))
        return plain_prompt(prompt, budget)

    def encode(self, prompt: str, budget: int, reasoning_mode: str | None = None):
        mode = self.resolve_mode(reasoning_mode)
        if getattr(self.tokenizer, "chat_template", None):
            enc = self.tokenizer.apply_chat_template(
                self.messages(prompt, budget), add_generation_prompt=True, return_tensors="pt", return_dict=True,
                **self.template_kwargs(mode))
            return enc["input_ids"]
        return self.tokenizer(plain_prompt(prompt, budget), return_tensors="pt").input_ids

    def _think_close_id(self):
        tid = self.tokenizer.convert_tokens_to_ids(THINK_CLOSE)
        unk = getattr(self.tokenizer, "unk_token_id", None)
        return None if tid is None or tid == unk else tid

    def generate(self, prompt: str, max_new_tokens: int, reasoning_budget: int,
                 reasoning_mode: str | None = None) -> GenerationOutput:
        import torch

        mode = self.resolve_mode(reasoning_mode)
        ids = self.encode(prompt, reasoning_budget, mode).to(self.device)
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
        return self._package(new.tolist(), int(ids.shape[1]), finish, mode)

    def _package(self, new_ids: list, prompt_tokens: int, finish: str, mode: str) -> GenerationOutput:
        """Split the thinking block from the answer, by token where possible."""
        raw = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        close_id = self._think_close_id()
        n_new = len(new_ids)
        if close_id is not None and close_id in new_ids:
            cut = new_ids.index(close_id) + 1
            thinking = self.tokenizer.decode(new_ids[:cut], skip_special_tokens=True)
            thinking = thinking.replace(THINK_OPEN, "").replace(THINK_CLOSE, "").strip()
            answer = self.tokenizer.decode(new_ids[cut:], skip_special_tokens=True).strip()
            thinking_tokens = cut
        else:
            thinking, answer = split_thinking(raw)
            thinking_tokens = n_new if (thinking and not answer) else 0
        return GenerationOutput(
            text=answer,
            prompt_tokens=prompt_tokens,
            generated_tokens=n_new,
            finish_reason=finish,
            precision=self._precision,
            reasoning_mode=mode,
            thinking_tokens=thinking_tokens,
            answer_tokens=n_new - thinking_tokens,
            thinking_text=thinking,
        )
