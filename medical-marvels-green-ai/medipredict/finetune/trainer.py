"""LoRA / QLoRA fine-tuning of one open-weight causal LM on prepared MedQuAD data.

Designed for a single consumer GPU (default target: RTX 3080, 10 GB):
  * bf16 LoRA on small models; 4-bit QLoRA for 8B via medipredict.finetune.qlora (NOT
    peft.prepare_model_for_kbit_training, which would upcast the 8B embeddings to fp32).
  * Loss is computed on the answer tokens only (prompt tokens masked).
  * Prompts are built with medipredict.prompting — identical to inference.
  * Training energy is recorded with the same Meter backends as inference
    (NVML GPU counter = "measured"; otherwise labeled estimate/unsupported),
    so the one-off training cost can be amortized against per-query savings.
  * Outbound network is blocked during the training loop (local_only); the only
    network use is the optional one-time base-model download before training.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from ..config import resolve_path
from ..local_only import local_only
from ..measurement import Meter
from ..prompting import build_messages, plain_prompt
from .data import read_jsonl

IGNORE = -100


# --------------------------------------------------------------------------- tokenization
QWEN3_EMPTY_THINK = "<think>\n\n</think>\n\n"
IM_END = "<|im_end|>"


class TemplateError(RuntimeError):
    pass


def _ids(x) -> list[int]:
    if not isinstance(x, list):  # transformers 5.x returns a BatchEncoding
        x = x["input_ids"]
    return list(x)


def qwen3_prompt_text(tokenizer, question: str, system: str | None = None, context: list | None = None,
                      thinking: bool = False) -> str:
    """Qwen3 chat template, rendered EXPLICITLY in non-thinking mode.

    With enable_thinking=False the official template ends the generation prompt
    with an empty think block ("<think>\n\n</think>\n\n"); the training target
    then follows it, exactly as Ollama serves think=false at inference.
    """
    from ..thinking.prompts import messages_for

    return tokenizer.apply_chat_template(messages_for({"question": question, "system": system, "context": context}),
                                         tokenize=False, add_generation_prompt=True, enable_thinking=thinking)


def qwen3_think_target(reasoning: str, answer: str) -> str:
    """What Qwen3 writes in Thinking mode: its reasoning in a think block, then the visible answer."""
    return f"<think>\n{reasoning.strip()}\n</think>\n\n{answer.strip()}"


def check_qwen3_template(tokenizer) -> dict:
    """Fail loudly if this tokenizer's chat template is not Qwen3-style hybrid thinking."""
    from ..thinking.prompts import messages_for

    msgs = messages_for({"question": "What is anemia?"})
    off = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    on = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    if not off.endswith("<|im_start|>assistant\n" + QWEN3_EMPTY_THINK):
        raise TemplateError("chat template does not render the Qwen3 non-thinking prompt "
                            "(expected an empty <think></think> block). Is this a Qwen3 tokenizer?")
    if on.endswith(QWEN3_EMPTY_THINK):
        raise TemplateError("chat template ignores enable_thinking=True; cannot tell the modes apart")
    full = tokenizer.apply_chat_template(msgs + [{"role": "assistant", "content": "Anemia is low hemoglobin."}],
                                         tokenize=False)
    if not full.startswith(off + "Anemia is low hemoglobin." + IM_END):
        raise TemplateError("prompt + target does not reproduce the template's own rendering of the "
                            "assistant turn; training format would not match inference")
    im_end = tokenizer.convert_tokens_to_ids(IM_END)
    if im_end is None or im_end == tokenizer.unk_token_id:
        raise TemplateError(f"{IM_END} is not a single special token")
    return {"non_thinking_suffix_ok": True, "thinking_prompt_differs": True, "full_turn_matches": True,
            "im_end_id": im_end}


def encode_example(tokenizer, ex: dict, max_len: int) -> dict | None:
    """input_ids = prompt + target + end token; labels mask the prompt.

    Formats:
      * style "qwen3_nothink": Qwen3 chat template with enable_thinking=False,
        MediPredict system prompt, target = final answer, terminated by <|im_end|>.
      * style "qwen3_think" (v3): enable_thinking=True; target = <think>reasoning</think> + answer,
        teaching concise reasoning for the same answer.
      Both accept ex["context"] (earlier turns of a follow-up); only the final answer is trained.
      * default ("budget_hint", v0.2): budget-hinted prompt for small models.
    Returns None (example skipped) if the full target does not fit in max_len:
    cutting it would teach the model to stop mid-sentence.
    """
    target_text = ex["target"]
    if ex.get("style") in ("qwen3_nothink", "qwen3_think"):
        think = ex["style"] == "qwen3_think"
        prompt_ids = _ids(tokenizer(qwen3_prompt_text(tokenizer, ex["question"], ex.get("system"), ex.get("context"),
                                                      thinking=think), add_special_tokens=False))
        end = [tokenizer.convert_tokens_to_ids(IM_END)]
        if think:
            target_text = qwen3_think_target(ex.get("reasoning", ""), ex["target"])
    else:
        if getattr(tokenizer, "chat_template", None):
            prompt_ids = _ids(tokenizer.apply_chat_template(
                build_messages(ex["question"], ex["budget"]), add_generation_prompt=True, tokenize=True))
        else:
            prompt_ids = _ids(tokenizer(plain_prompt(ex["question"], ex["budget"]), add_special_tokens=False))
        end = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []
    target_ids = _ids(tokenizer(target_text, add_special_tokens=False)) + end
    if len(prompt_ids) + len(target_ids) > max_len:
        return None
    return {
        "input_ids": prompt_ids + target_ids,
        "labels": [IGNORE] * len(prompt_ids) + target_ids,
    }


@dataclass
class PadCollator:
    pad_id: int

    def __call__(self, batch: list[dict]) -> dict:
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), IGNORE, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            labels[i, :L] = torch.tensor(b["labels"])
            mask[i, :L] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}


class _ListDataset:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


# --------------------------------------------------------------------------- energy callback
def make_energy_callback(meter: Meter, log: list):
    from transformers import TrainerCallback

    class EnergyCallback(TrainerCallback):
        """Reads energy counters at train start/end and at every logging step."""

        def __init__(self):
            self.t0 = self.r0 = self.n0 = None

        def _read(self):
            r = meter.rapl.read() if meter.rapl and meter.rapl.available else None
            n = meter.nvml.read() if meter.nvml and meter.nvml.available else None
            return time.perf_counter(), time.process_time(), r, n

        def _delta(self, now) -> dict:
            t, c, r, n = now
            d = {"wall_s": t - self.t0[0], "cpu_time_s": c - self.t0[1]}
            if r is not None:
                d["rapl_cpu_package_j"] = meter.rapl.delta_j(self.t0[2], r)
            if n is not None:
                d["nvml_gpu_j"] = meter.nvml.delta_j(self.t0[3], n)
            return d

        def on_train_begin(self, args, state, control, **kw):
            self.t0 = self._read()

        def on_log(self, args, state, control, logs=None, **kw):
            if self.t0:
                log.append({"step": state.global_step, **(logs or {}), **self._delta(self._read())})

        def on_train_end(self, args, state, control, **kw):
            log.append({"step": state.global_step, "final": True, **self._delta(self._read())})

    return EnergyCallback()


def summarize_training_energy(final: dict, meter: Meter) -> dict:
    comps = {k: v for k, v in final.items() if k.endswith("_j")}
    if comps:
        total, label = sum(comps.values()), "measured"
        method = "+".join(k.split("_")[0] for k in comps)
    elif meter.estimate:
        total, label = final["cpu_time_s"] * meter.watts_per_core, "estimated"
        method = f"cpu_time_x_{meter.watts_per_core:g}W_per_core (GPU energy NOT included)"
    else:
        total, label, method = None, "unsupported", "none"
    return {
        "energy_j": total, "energy_kwh": None if total is None else total / 3.6e6,
        "energy_label": label, "energy_method": method, "components": comps,
        "wall_s": final["wall_s"], "cpu_time_s": final["cpu_time_s"],
    }


# --------------------------------------------------------------------------- main entry
def train(ft: dict, measurement_cfg: dict) -> dict:
    import torch
    from peft import LoraConfig, get_peft_model

    from .qlora import enable_checkpointing, make_probe_callback, prepare_4bit_for_lora, verify_lora_setup, vram_snapshot
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    m, d, t, lcfg = ft["model"], ft["data"], ft["training"], ft["lora"]
    seed = int(t.get("seed", 42))
    set_seed(seed)
    out_dir = resolve_path(ft["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    local_only_files = not bool(m.get("allow_download", False))
    base_ref = str(resolve_path(m["base_model"])) if resolve_path(m["base_model"]).exists() else m["base_model"]
    cuda = torch.cuda.is_available() and m.get("device", "auto") != "cpu"
    bf16 = cuda and torch.cuda.is_bf16_supported() and t.get("bf16", True)

    tokenizer = AutoTokenizer.from_pretrained(base_ref, local_files_only=local_only_files)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    template_check = check_qwen3_template(tokenizer) if str(d.get("format", "")).startswith("qwen3_") else None

    vram_before = None
    if cuda:
        free, total_b = torch.cuda.mem_get_info()
        vram_before = {"free_mib": round(free / 2**20), "total_mib": round(total_b / 2**20)}
        min_free = float(t.get("min_free_vram_mib", 0))
        if min_free and vram_before["free_mib"] < min_free:
            raise RuntimeError(f"only {vram_before['free_mib']} MiB VRAM free (< {min_free:.0f}). "
                               "Stop other GPU users first, e.g. `ollama stop qwen3:8b`.")
        torch.cuda.reset_peak_memory_stats()

    qlora = bool(m.get("qlora_4bit") and cuda)
    # dtype for every frozen non-4-bit weight (embeddings, output head); stated explicitly so
    # they can never load as fp32 by default.
    keep_dtype = torch.bfloat16 if bf16 else (torch.float16 if cuda else torch.float32)
    load_kwargs = {"local_files_only": local_only_files, "dtype": keep_dtype}
    if qlora:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
        load_kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(base_ref, **load_kwargs)
    vram_stages = [vram_snapshot("after_load")]
    gc_kwargs = {"use_reentrant": False}
    use_gc = bool(t.get("gradient_checkpointing", True))
    prep_report = None
    if qlora:
        # NOT peft.prepare_model_for_kbit_training: it would copy the 622M-parameter embedding
        # and output head to fp32 (2.32 GiB each). See medipredict/finetune/qlora.py.
        prep_report = prepare_4bit_for_lora(model, keep_dtype, gradient_checkpointing=use_gc, gc_kwargs=gc_kwargs)
    else:
        for p_ in model.parameters():
            p_.requires_grad = False
        if use_gc:
            enable_checkpointing(model, gc_kwargs)
            model.enable_input_require_grads()
        model.config.use_cache = False
    vram_stages.append(vram_snapshot("after_prepare"))

    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=int(lcfg["r"]), lora_alpha=int(lcfg["alpha"]),
        lora_dropout=float(lcfg["dropout"]), target_modules=lcfg["target_modules"], bias="none"),
        autocast_adapter_dtype=True)  # adapters in fp32
    lora_check = verify_lora_setup(model, lcfg["target_modules"], keep_dtype,
                                   n_layers=getattr(model.config, "num_hidden_layers", None))
    vram_stages.append(vram_snapshot("after_lora"))
    trainable, total = model.get_nb_trainable_parameters()

    max_len = int(t["max_seq_len"])

    def load_split(name, limit):
        rows = read_jsonl(resolve_path(d["prepared_dir"]) / f"{name}.jsonl")
        if limit:
            rows = rows[: int(limit)]
        enc = [encode_example(tokenizer, r, max_len) for r in rows]
        return [e for e in enc if e is not None], len(rows) - sum(e is not None for e in enc)

    train_items, skipped_tr = load_split("train", d.get("max_train_examples"))
    val_items, skipped_va = load_split("val", d.get("max_val_examples"))
    if t.get("longest_first"):  # memory probe: train only on the longest examples (worst case)
        train_items.sort(key=lambda e: len(e["input_ids"]), reverse=True)
        train_items = train_items[: int(t.get("probe_examples", 64))]
    longest = max((len(e["input_ids"]) for e in train_items), default=0)

    import inspect

    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    warmup = float(t.get("warmup_ratio", 0.03))
    # transformers 4.x: warmup_ratio; 5.x: warmup_steps (float < 1 is a ratio).
    warmup_kw = {"warmup_ratio": warmup} if "warmup_ratio" in ta_params else {"warmup_steps": warmup}

    args = TrainingArguments(
        **warmup_kw,
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=int(t["per_device_batch_size"]),
        per_device_eval_batch_size=int(t["per_device_batch_size"]),
        gradient_accumulation_steps=int(t["gradient_accumulation_steps"]),
        learning_rate=float(t["learning_rate"]),
        num_train_epochs=float(t["num_train_epochs"]),
        max_steps=int(t.get("max_steps", -1)),
        lr_scheduler_type=t.get("lr_scheduler", "cosine"),
        weight_decay=float(t.get("weight_decay", 0.0)),
        logging_steps=int(t["logging_steps"]),
        eval_strategy="steps", eval_steps=int(t["eval_steps"]),
        save_strategy="steps", save_steps=int(t["eval_steps"]), save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        bf16=bf16, fp16=False,
        seed=seed, data_seed=seed,
        dataloader_num_workers=0,  # Windows-safe
        report_to="none",
        use_cpu=not cuda,
        optim=t.get("optim", "adamw_torch") if cuda else "adamw_torch",
    )
    meter = Meter(measurement_cfg)
    energy_log: list = []
    probe: dict = {}
    trainer = Trainer(
        model=model, args=args,
        train_dataset=_ListDataset(train_items), eval_dataset=_ListDataset(val_items),
        data_collator=PadCollator(tokenizer.pad_token_id),
        callbacks=[make_energy_callback(meter, energy_log), make_probe_callback(probe)],
    )
    with local_only(True):
        result = trainer.train()
        peak = None
        if cuda:
            peak = {"max_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20),
                    "max_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20)}
        eval_metrics = trainer.evaluate() if not t.get("skip_final_eval") else {}

    adapter_dir = out_dir / "adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    final = next(e for e in reversed(energy_log) if e.get("final"))
    grads = probe.get("gradients", [])
    bad_grads = [g for g in grads if not g["ok"]]
    summary = {
        "base_model": m["base_model"],
        "adapter_dir": str(adapter_dir),
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "bf16": bf16, "qlora_4bit": bool(m.get("qlora_4bit") and cuda),
        "trainable_params": trainable, "total_params": total,
        "train_examples": len(train_items), "val_examples": len(val_items),
        "skipped_too_long_for_max_seq_len": skipped_tr + skipped_va,
        "longest_train_sequence_tokens": longest,
        "format": d.get("format", "budget_hint"), "chat_template_check": template_check,
        "vram_before_load": vram_before, "peak_vram_during_training": peak,
        "per_device_batch_size": int(t["per_device_batch_size"]), "max_seq_len": max_len,
        "gradient_checkpointing": use_gc, "optim": args.optim,
        "kbit_preparation": prep_report, "lora_check": lora_check,
        "vram_stages": vram_stages + probe.get("memory", []),
        "gradient_checks": {"optimizer_steps_checked": len(grads), "all_ok": bool(grads) and not bad_grads,
                            "first": grads[:3], "last": grads[-1] if grads else None, "failures": bad_grads[:5]},
        "train_metrics": result.metrics, "eval_metrics": eval_metrics,
        "global_step": int(trainer.state.global_step),
        "training_energy": summarize_training_energy(final, meter),
        "measurement_capabilities": meter.capabilities(),
        "note": "LoRA fine-tune on public MedQuAD (CC BY 4.0). Not clinically validated.",
    }
    with open(out_dir / "training_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    with open(out_dir / "training_log.jsonl", "w", encoding="utf-8") as fh:
        for e in energy_log:
            fh.write(json.dumps(e, default=str) + "\n")
    with open(out_dir / "finetune_config.json", "w", encoding="utf-8") as fh:
        json.dump(ft, fh, indent=2)
    return summary


def merge_adapter(base_model: str, adapter_dir: str, out_dir: str, dtype: str = "bf16", allow_download: bool = False) -> str:
    """Merge LoRA weights into the base model -> standalone local model folder."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base_ref = str(resolve_path(base_model)) if resolve_path(base_model).exists() else base_model
    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    # CPU merge: an 8B model needs ~17 GB of free RAM in bf16.
    model = AutoModelForCausalLM.from_pretrained(base_ref, dtype=torch_dtype, local_files_only=not allow_download,
                                                 device_map="cpu", low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, str(resolve_path(adapter_dir))).merge_and_unload()
    out = resolve_path(out_dir)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(resolve_path(adapter_dir))).save_pretrained(str(out))
    Path(out, "MEDIPREDICT_MODEL_CARD.md").write_text(
        f"# MediPredict-AI fine-tuned model\n\nBase: `{base_model}`\nAdapter: `{adapter_dir}`\n"
        "Training data: MedQuAD (Ben Abacha & Demner-Fushman, 2019), CC BY 4.0. "
        "Format: final answers only, Qwen3 non-thinking chat format where applicable.\n\n"
        "**Research prototype. Not clinically validated. Not medical advice.**\n", encoding="utf-8")
    return str(out)
