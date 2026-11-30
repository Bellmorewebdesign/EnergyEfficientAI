"""4-bit QLoRA preparation without fp32 upcasts of the embedding / output head (CPU tests).

bitsandbytes 4-bit layers need CUDA, so 4-bit weights are represented here by a
stand-in Params4bit parameter, and Qwen3-8B's real dimensions are checked on the
meta device (no memory allocated). The real 4-bit path runs only on the RTX 3080.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from medipredict.finetune import trainer as trainer_mod  # noqa: E402
from medipredict.finetune.qlora import (gradient_report, prepare_4bit_for_lora, upcast_plan,  # noqa: E402
                                        verify_lora_setup)
from tiny_assets import build_tiny_model  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class Params4bit(torch.nn.Parameter):
    """Stand-in with the class name bitsandbytes uses for 4-bit weights."""


def _tiny(tmp_path, tie=False):
    from transformers import AutoModelForCausalLM

    path = tmp_path / ("tied" if tie else "untied")
    if not path.exists():
        build_tiny_model(path, "qwen3", tie=tie)
    return AutoModelForCausalLM.from_pretrained(str(path), dtype=torch.bfloat16)


def _lora(model):
    from peft import LoraConfig, get_peft_model

    return get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, lora_dropout=0.0,
                                            target_modules=TARGETS, bias="none"), autocast_adapter_dtype=True)


def test_trainer_no_longer_uses_peft_upcasting_helper():
    import inspect

    src = inspect.getsource(trainer_mod.train)
    assert "prepare_model_for_kbit_training(" not in src
    assert "prepare_4bit_for_lora(" in src


def test_qwen3_8b_dimensions_identify_the_2_32_gib_upcasts():
    """At real Qwen3-8B sizes (meta device: no memory), the largest fp32 upcasts are
    the input embedding and the untied output head, 2.32 GiB each."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(vocab_size=151936, hidden_size=4096, intermediate_size=12288, num_hidden_layers=36,
                      num_attention_heads=32, num_key_value_heads=8, head_dim=128, tie_word_embeddings=False)
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
    plan = upcast_plan(model)
    top = {d["name"]: d for d in plan[:2]}
    assert set(top) == {"model.embed_tokens.weight", "lm_head.weight"}
    assert all(d["shape"] == [151936, 4096] and abs(d["fp32_gib"] - 2.318) < 0.001 for d in top.values())
    # In a real 4-bit load the *_proj linear layers are Params4bit and never upcast; on the meta
    # device they are plain bf16, so exclude them. What remains besides the two big matrices is norms.
    rest = [d for d in plan[2:] if not d["name"].endswith("proj.weight")]
    assert rest and all("norm" in d["name"] and d["fp32_gib"] < 0.001 for d in rest)

    rep = prepare_4bit_for_lora(model, torch.bfloat16, gradient_checkpointing=False)
    assert model.model.embed_tokens.weight.dtype == torch.bfloat16 and model.lm_head.weight.dtype == torch.bfloat16
    assert rep["largest_upcast_avoided"]["fp32_gib"] == pytest.approx(2.318, abs=0.001)
    assert rep["norm_modules_in_fp32"] == 36 * 4 + 1  # input/post-attn/q/k norms per layer + final norm


def test_prepare_keeps_bf16_embeddings_fp32_norms_and_4bit_layers(tmp_path):
    model = _tiny(tmp_path)
    layer = model.model.layers[0].mlp.down_proj
    fake = Params4bit(layer.weight.data.to(torch.uint8), requires_grad=False)
    layer.weight = fake
    before = {n: p.dtype for n, p in model.named_parameters()}

    rep = prepare_4bit_for_lora(model, torch.bfloat16, gradient_checkpointing=True)

    after = {n: p for n, p in model.named_parameters()}
    assert after["model.embed_tokens.weight"].dtype == torch.bfloat16
    assert after["lm_head.weight"].dtype == torch.bfloat16
    assert layer.weight is fake and layer.weight.dtype == torch.uint8  # 4-bit layer untouched
    for name, mod in model.named_modules():
        if "Norm" in mod.__class__.__name__:
            assert mod.weight.dtype == torch.float32, name
    upcast = [n for n, p in after.items() if p.dtype == torch.float32 and before[n] != torch.float32]
    assert upcast and all("norm" in n for n in upcast)  # only normalization weights became fp32
    assert not any(p.requires_grad for p in model.parameters())
    gc_on = getattr(model, "is_activation_checkpointing", None)
    assert (gc_on if gc_on is not None else model.is_gradient_checkpointing) and model.config.use_cache is False
    assert rep["params_4bit"] == 1 and rep["gc_kwargs"] == {"use_reentrant": False}


def test_only_adapters_trainable_and_gradients_finite_nonzero(tmp_path):
    model = _tiny(tmp_path)
    prepare_4bit_for_lora(model, torch.bfloat16, gradient_checkpointing=True)
    model = _lora(model)
    chk = verify_lora_setup(model, TARGETS, torch.bfloat16, n_layers=2)
    assert chk["lora_layers"] == 14 and chk["trainable_tensors"] == 28 and chk["adapter_dtype"] == "float32"

    model.train()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.05)
    ids = torch.randint(5, 300, (1, 24))
    reports = []
    for step in (1, 2):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        reports.append(gradient_report(model, step))
        opt.step()
        opt.zero_grad(set_to_none=True)
    r1, r2 = reports
    assert r1["ok"] and r1["zero_lora_B"] == 0 and r1["nonfinite"] == 0 and r1["missing_grad"] == 0
    assert r1["lora_A_checked"] == 0  # B starts at zero, so A's gradient is legitimately zero at step 1
    assert r2["ok"] and r2["lora_A_checked"] == r2["lora_A_total"] == 14 and r2["zero_lora_A_with_nonzero_B"] == 0
    assert r1["frozen_with_grad"] == r2["frozen_with_grad"] == 0
    assert model.get_input_embeddings().weight.grad is None


def test_gradient_report_flags_nan_and_missing(tmp_path):
    model = _lora(_tiny(tmp_path))
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.grad = torch.zeros_like(p)
    first_b = next(p for n, p in model.named_parameters() if ".lora_B." in n)
    first_b.grad[0, 0] = float("nan")
    r = gradient_report(model, 1)
    assert not r["ok"] and r["nonfinite"] == 1 and r["zero_lora_B"] > 0


def test_verify_rejects_trainable_base_or_wrong_layers(tmp_path):
    model = _tiny(tmp_path)
    prepare_4bit_for_lora(model, torch.bfloat16, gradient_checkpointing=False)
    model = _lora(model)
    with pytest.raises(RuntimeError, match="expected 35"):
        verify_lora_setup(model, TARGETS, torch.bfloat16, n_layers=5)
    model.get_input_embeddings().weight.requires_grad = True
    with pytest.raises(RuntimeError, match="non-adapter parameters are trainable"):
        verify_lora_setup(model, TARGETS, torch.bfloat16, n_layers=2)
