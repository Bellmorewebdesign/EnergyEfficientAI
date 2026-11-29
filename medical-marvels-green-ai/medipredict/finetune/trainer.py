"""LoRA fine-tuning of one small open-weight causal LM on prepared MedQuAD data.

Designed for a single consumer GPU (default target: RTX 3080, 10 GB):
  * bf16 LoRA on Qwen2.5-0.5B/1.5B-Instruct fits comfortably with gradient
    checkpointing; optional QLoRA (4-bit base) for larger models.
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
def encode_example(tokenizer, ex: dict, max_len: int) -> dict | None:
    """input_ids = prompt + target + eos; labels mask the prompt.

    Returns None (example skipped) if the full target does not fit in max_len:
    cutting it would teach the model to stop mid-sentence. Answers are already
    trimmed to their budget at preparation time, so this is rare at max_len=768.
    """
    if getattr(tokenizer, "chat_template", None):
        prompt_ids = tokenizer.apply_chat_template(
            build_messages(ex["question"], ex["budget"]), add_generation_prompt=True, tokenize=True)
        if not isinstance(prompt_ids, list):  # transformers 5.x returns a BatchEncoding
            prompt_ids = prompt_ids["input_ids"]
    else:
        prompt_ids = tokenizer(plain_prompt(ex["question"], ex["budget"]), add_special_tokens=False)["input_ids"]
    prompt_ids = list(prompt_ids)
    target_ids = tokenizer(ex["target"], add_special_tokens=False)["input_ids"]
    eos = tokenizer.eos_token_id
    if len(prompt_ids) + len(target_ids) + 1 > max_len:
        return None
    target_ids = target_ids + ([eos] if eos is not None else [])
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
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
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

    load_kwargs = {"local_files_only": local_only_files}
    if m.get("qlora_4bit") and cuda:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if bf16 else torch.float16)
        load_kwargs["device_map"] = {"": 0}
    else:
        load_kwargs["dtype"] = torch.bfloat16 if bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(base_ref, **load_kwargs)
    if m.get("qlora_4bit") and cuda:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=t.get("gradient_checkpointing", True))
    elif t.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.config.use_cache = False

    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=int(lcfg["r"]), lora_alpha=int(lcfg["alpha"]),
        lora_dropout=float(lcfg["dropout"]), target_modules=lcfg["target_modules"], bias="none"))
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
    )
    meter = Meter(measurement_cfg)
    energy_log: list = []
    trainer = Trainer(
        model=model, args=args,
        train_dataset=_ListDataset(train_items), eval_dataset=_ListDataset(val_items),
        data_collator=PadCollator(tokenizer.pad_token_id),
        callbacks=[make_energy_callback(meter, energy_log)],
    )
    with local_only(True):
        result = trainer.train()
        eval_metrics = trainer.evaluate()

    adapter_dir = out_dir / "adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    final = next(e for e in reversed(energy_log) if e.get("final"))
    summary = {
        "base_model": m["base_model"],
        "adapter_dir": str(adapter_dir),
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "bf16": bf16, "qlora_4bit": bool(m.get("qlora_4bit") and cuda),
        "trainable_params": trainable, "total_params": total,
        "train_examples": len(train_items), "val_examples": len(val_items),
        "skipped_too_long_for_max_seq_len": skipped_tr + skipped_va,
        "train_metrics": result.metrics, "eval_metrics": eval_metrics,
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
    model = AutoModelForCausalLM.from_pretrained(base_ref, dtype=torch_dtype, local_files_only=not allow_download)
    model = PeftModel.from_pretrained(model, str(resolve_path(adapter_dir))).merge_and_unload()
    out = resolve_path(out_dir)
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(resolve_path(adapter_dir))).save_pretrained(str(out))
    Path(out, "MEDIPREDICT_MODEL_CARD.md").write_text(
        f"# MediPredict-AI fine-tuned model\n\nBase: `{base_model}`\nAdapter: `{adapter_dir}`\n"
        "Training data: MedQuAD (Ben Abacha & Demner-Fushman, 2019), CC BY 4.0.\n\n"
        "**Research prototype. Not clinically validated. Not medical advice.**\n", encoding="utf-8")
    return str(out)
