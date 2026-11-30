"""Memory-safe 4-bit QLoRA preparation (replaces peft.prepare_model_for_kbit_training).

Why: peft's helper casts EVERY non-4-bit fp16/bf16 parameter to fp32. For
Qwen3-8B that includes the input embedding and the (untied) output head, each
151,936 x 4,096 = 622.3M parameters: 1.16 GiB in bf16 but 2.32 GiB in fp32.
On a 10 GB RTX 3080 the second 2.32 GiB allocation does not fit.

What this module does instead, before any large allocation:
  * freezes every base parameter (requires_grad=False);
  * leaves 4-bit (bitsandbytes Params4bit) base layers untouched;
  * keeps the frozen input embedding and output head in bf16 (fp16 only on GPUs
    without bf16) — they receive no gradient, so fp32 copies buy nothing;
  * upcasts only normalization weights to fp32 (RMSNorm/LayerNorm; a few hundred
    thousand parameters) for numerically stable normalization;
  * casts the output head's input to the head's dtype (fp32 norm output ->
    bf16 head), so no fp32 copy of the head is ever needed;
  * enables gradient checkpointing (non-reentrant) with use_cache disabled.
LoRA adapters are created afterwards by peft in fp32 (autocast_adapter_dtype).
"""

from __future__ import annotations

import math
import re

LORA_PARAM = re.compile(r"\.lora_(A|B)\.[^.]+\.weight$")


def _gib(nbytes: float) -> float:
    return round(nbytes / 2**30, 3)


def is_4bit(param) -> bool:
    return param.__class__.__name__ == "Params4bit"


def _is_norm(module) -> bool:
    name = module.__class__.__name__
    return "Norm" in name and hasattr(module, "weight")


def vram_snapshot(label: str) -> dict:
    """PyTorch allocator view + whole-device view (includes CUDA context and other processes)."""
    import torch

    if not torch.cuda.is_available():
        return {"stage": label, "cuda": False}
    free, total = torch.cuda.mem_get_info()
    snap = {
        "stage": label,
        "allocated_gib": _gib(torch.cuda.memory_allocated()),
        "reserved_gib": _gib(torch.cuda.memory_reserved()),
        "peak_allocated_gib": _gib(torch.cuda.max_memory_allocated()),
        "peak_reserved_gib": _gib(torch.cuda.max_memory_reserved()),
        "device_used_gib": _gib(total - free),
        "device_total_gib": _gib(total),
    }
    print(f"[vram] {label}: allocated {snap['allocated_gib']} GiB, peak {snap['peak_allocated_gib']} GiB, "
          f"device used {snap['device_used_gib']}/{snap['device_total_gib']} GiB", flush=True)
    return snap


def enable_checkpointing(model, gc_kwargs: dict) -> None:
    """transformers 5 renamed gradient_checkpointing_enable -> activation_checkpointing_enable."""
    import inspect

    fn = getattr(model, "activation_checkpointing_enable", None) or model.gradient_checkpointing_enable
    params = inspect.signature(fn).parameters
    key = next((k for k in ("activation_checkpointing_kwargs", "gradient_checkpointing_kwargs") if k in params), None)
    fn(**({key: gc_kwargs} if key else {}))


def upcast_plan(model) -> list[dict]:
    """What peft's helper WOULD cast to fp32 (diagnostic; nothing is changed)."""
    import torch

    out = []
    for name, p in model.named_parameters():
        if not is_4bit(p) and p.dtype in (torch.float16, torch.bfloat16):
            out.append({"name": name, "shape": list(p.shape), "dtype": str(p.dtype).replace("torch.", ""),
                        "fp32_gib": _gib(p.numel() * 4)})
    return sorted(out, key=lambda d: -d["fp32_gib"])


def prepare_4bit_for_lora(model, keep_dtype, norm_dtype=None, gradient_checkpointing: bool = True,
                          gc_kwargs: dict | None = None) -> dict:
    import torch

    norm_dtype = norm_dtype or torch.float32
    plan = upcast_plan(model)
    n4_before = sum(1 for p in model.parameters() if is_4bit(p))

    for p in model.parameters():
        p.requires_grad = False

    norm_params, kept, recast = [], [], []
    norm_ids = set()
    for mname, mod in model.named_modules():
        if _is_norm(mod) and mod.weight is not None and not is_4bit(mod.weight):
            norm_ids.add(id(mod.weight))
            if mod.weight.dtype != norm_dtype:
                mod.weight.data = mod.weight.data.to(norm_dtype)  # tiny: hidden_size or head_dim elements
            norm_params.append(mname)
    for name, p in model.named_parameters():
        if is_4bit(p) or id(p) in norm_ids:
            continue
        if p.dtype == torch.float32 and keep_dtype != torch.float32:
            # loaded in fp32 by mistake: bring frozen non-norm params DOWN to the keep dtype
            p.data = p.data.to(keep_dtype)
            recast.append(name)
        kept.append({"name": name, "dtype": str(p.dtype).replace("torch.", ""), "gib": _gib(p.numel() * p.element_size())})

    head = model.get_output_embeddings()
    if head is not None:
        def _cast_to_head(module, args):
            x = args[0]
            return (x.to(module.weight.dtype),) + tuple(args[1:]) if x.dtype != module.weight.dtype else None

        head.register_forward_pre_hook(_cast_to_head)

    gc_kwargs = gc_kwargs if gc_kwargs is not None else {"use_reentrant": False}
    if gradient_checkpointing:
        if gc_kwargs.get("use_reentrant", False) and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        enable_checkpointing(model, gc_kwargs)
    model.config.use_cache = False

    n4_after = sum(1 for p in model.parameters() if is_4bit(p))
    if n4_after != n4_before:
        raise RuntimeError(f"4-bit parameter count changed during preparation ({n4_before} -> {n4_after})")
    return {
        "peft_would_upcast_to_fp32": plan[:5],
        "peft_would_upcast_total_fp32_gib": round(sum(d["fp32_gib"] for d in plan), 3),
        "largest_upcast_avoided": plan[0] if plan else None,
        "kept_dtype_non_norm": kept[:5] + ([{"...": f"{len(kept) - 5} more"}] if len(kept) > 5 else []),
        "recast_down_from_fp32": recast,
        "norm_modules_in_fp32": len(norm_params),
        "params_4bit": n4_after,
        "gradient_checkpointing": gradient_checkpointing,
        "gc_kwargs": gc_kwargs,
    }


# --------------------------------------------------------------------------- trainable check
def verify_lora_setup(model, target_modules: list[str], keep_dtype, n_layers: int | None = None) -> dict:
    """Only LoRA A/B of the configured target modules may be trainable; base must be frozen."""
    import torch
    from peft.tuners.lora import LoraLayer

    problems = []
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    non_lora = [n for n, _ in trainable if not LORA_PARAM.search(n)]
    if non_lora:
        problems.append(f"non-adapter parameters are trainable: {non_lora[:5]}")
    lora_layers = [(n, m) for n, m in model.named_modules() if isinstance(m, LoraLayer)]
    wrong_target = [n for n, _ in lora_layers if n.rsplit(".", 1)[-1] not in target_modules]
    if wrong_target:
        problems.append(f"LoRA attached outside target modules: {wrong_target[:5]}")
    if n_layers is not None:
        expected = n_layers * len(target_modules)
        if len(lora_layers) != expected:
            problems.append(f"expected {expected} LoRA layers ({n_layers} x {len(target_modules)}), found {len(lora_layers)}")
    if len(trainable) != 2 * len(lora_layers):
        problems.append(f"expected {2 * len(lora_layers)} trainable tensors (A and B per layer), found {len(trainable)}")
    not_fp32 = [n for n, p in trainable if p.dtype != torch.float32]
    if not_fp32:
        problems.append(f"adapter weights not fp32: {not_fp32[:3]}")
    emb, head = model.get_input_embeddings(), model.get_output_embeddings()
    for label, mod in (("input embedding", emb), ("output head", head)):
        if mod is not None and mod.weight.dtype != keep_dtype:
            problems.append(f"{label} is {mod.weight.dtype}, expected {keep_dtype}")
        if mod is not None and mod.weight.requires_grad:
            problems.append(f"{label} is trainable")
    if problems:
        raise RuntimeError("LoRA setup check failed:\n  - " + "\n  - ".join(problems))
    n_train = sum(p.numel() for _, p in trainable)
    return {"lora_layers": len(lora_layers), "trainable_tensors": len(trainable), "trainable_params": n_train,
            "adapter_dtype": "float32", "embedding_dtype": str(emb.weight.dtype).replace("torch.", ""),
            "head_dtype": str(head.weight.dtype).replace("torch.", "") if head is not None else None,
            "base_frozen": True}


# --------------------------------------------------------------------------- gradient check
def gradient_report(model, step: int) -> dict:
    """Check adapter gradients just before an optimizer step.

    Every trainable tensor must have a finite gradient. lora_B gradients must be
    nonzero. lora_A's gradient is exactly zero while its paired lora_B weight is
    still all-zero (peft initializes B to zero), so A is required to be nonzero
    only where B is already nonzero; `lora_A_checked` counts those. Frozen
    parameters must have no gradient at all.
    """
    import torch

    params = dict(model.named_parameters())
    missing, nonfinite, zero_a, zero_b, frozen_with_grad = [], [], [], [], []
    sq, n, a_checked, a_total = 0.0, 0, 0, 0
    for name, p in params.items():
        if not p.requires_grad:
            if p.grad is not None:
                frozen_with_grad.append(name)
            continue
        n += 1
        g = p.grad
        if g is None:
            missing.append(name)
            continue
        if not torch.isfinite(g).all():
            nonfinite.append(name)
            continue
        norm = float(g.detach().float().norm())
        sq += norm * norm
        if ".lora_B." in name:
            if norm == 0.0:
                zero_b.append(name)
        elif ".lora_A." in name:
            a_total += 1
            b = params.get(name.replace(".lora_A.", ".lora_B."))
            if b is not None and float(b.detach().float().abs().max()) > 0:
                a_checked += 1
                if norm == 0.0:
                    zero_a.append(name)
    ok = not (missing or nonfinite or zero_a or zero_b or frozen_with_grad)
    return {"optimizer_step": step, "trainable_tensors": n, "missing_grad": len(missing), "nonfinite": len(nonfinite),
            "zero_lora_B": len(zero_b), "zero_lora_A_with_nonzero_B": len(zero_a),
            "lora_A_checked": a_checked, "lora_A_total": a_total, "frozen_with_grad": len(frozen_with_grad),
            "grad_norm": round(math.sqrt(sq), 6), "ok": ok,
            "examples": (missing + nonfinite + zero_b + zero_a + frozen_with_grad)[:5]}


def make_probe_callback(records: dict):
    """Gradient check before each optimizer step; memory before/after each complete step."""
    from transformers import TrainerCallback

    class ProbeCallback(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()  # peak from here = training only
            records.setdefault("memory", []).append(vram_snapshot("train_begin"))

        def on_pre_optimizer_step(self, args, state, control, model=None, **kw):
            records.setdefault("gradients", []).append(gradient_report(model, state.global_step + 1))

        def on_optimizer_step(self, args, state, control, **kw):
            records.setdefault("memory", []).append(vram_snapshot(f"after_optimizer_step_{state.global_step + 1}"))

    return ProbeCallback()
