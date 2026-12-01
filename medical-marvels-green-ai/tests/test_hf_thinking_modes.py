"""Qwen3 direct/thinking modes in the HF backend (CPU, tiny Qwen3-architecture model + real LoRA adapter).

The tiny model has random weights, so its *content* is meaningless. Mode handling is
tested with scripted generations; the unpatched model is used to prove that the
adapter loads and changes outputs, and that both modes run end to end.
"""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from medipredict.models.hf_local import HFLocalModel  # noqa: E402
from medipredict.thinking.gpu import GpuEnergyMeter  # noqa: E402
from medipredict.thinking.prompts import SYSTEM_PROMPT  # noqa: E402
from tiny_assets import build_tiny_model  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
EMPTY_THINK = "<think>\n\n</think>\n\n"


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = tmp_path_factory.mktemp("q3")
    build_tiny_model(root / "base", "qwen3", tie=False)
    base = AutoModelForCausalLM.from_pretrained(str(root / "base"), dtype=torch.float32)
    peft_model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=TARGETS))
    torch.manual_seed(1)
    for n, p in peft_model.named_parameters():
        if ".lora_B." in n:  # nonzero B so the adapter really changes outputs
            p.data.normal_(0, 0.5)
    run = root / "run"
    peft_model.save_pretrained(str(run / "adapter"))
    AutoTokenizer.from_pretrained(str(root / "base")).save_pretrained(str(run / "adapter"))
    (run / "training_summary.json").write_text(json.dumps(
        {"global_step": 20, "train_examples": 200, "base_model": "tiny", "eval_metrics": {"eval_loss": 9.9}}))
    return root


def hf_cfg(root, adapter=True):
    return {"model_id": str(root / "base"), "adapter_path": str(root / "run" / "adapter") if adapter else None,
            "local_files_only": True, "device": "cpu", "initial_precision": "fp32", "prompt_style": "qwen3",
            "generation": {"do_sample": True, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 42}}


@pytest.fixture(scope="module")
def model(assets):
    return HFLocalModel(hf_cfg(assets))


def script_generation(model, think_in_direct=False):
    """Replace model.generate: continuation depends on what the TEMPLATE put at the end of the prompt."""
    tok = model.tokenizer

    def ids(text):
        return tok(text, add_special_tokens=False)["input_ids"]

    def fake_generate(input_ids, max_new_tokens, **kw):
        prompt = tok.decode(input_ids[0])
        if prompt.endswith(EMPTY_THINK):  # direct mode prompt
            cont = (ids("<think>leak</think>") if think_in_direct else []) + ids("Answer text here.")
        else:  # thinking mode prompt
            cont = ids("<think>") + ids("Step one. Step two.") + ids("</think>") + ids("\n\nAnswer text here.")
        cont = (cont + [tok.convert_tokens_to_ids("<|im_end|>")])[:max_new_tokens]
        return torch.cat([input_ids, torch.tensor([cont])], dim=1)

    model.model.generate = fake_generate


# ---------------------------------------------------------------- template / encoding
def test_enable_thinking_is_passed_explicitly(model, monkeypatch):
    seen = []
    orig = model.tokenizer.apply_chat_template

    def spy(*a, **kw):
        seen.append(kw.get("enable_thinking", "MISSING"))
        return orig(*a, **kw)

    monkeypatch.setattr(model.tokenizer, "apply_chat_template", spy)
    d = model.tokenizer.decode(model.encode("What is gout?", 64, "direct")[0])
    t = model.tokenizer.decode(model.encode("What is gout?", 64, "thinking")[0])
    assert seen == [False, True]
    assert d.endswith("<|im_start|>assistant\n" + EMPTY_THINK)
    assert t.endswith("<|im_start|>assistant\n") and not t.endswith(EMPTY_THINK)
    assert SYSTEM_PROMPT in d and SYSTEM_PROMPT in t and "What is gout?" in d and "What is gout?" in t
    with pytest.raises(ValueError):
        model.encode("q", 64, "quick")


def test_adapter_is_loaded_and_changes_outputs(assets, model):
    base = HFLocalModel(hf_cfg(assets, adapter=False))
    ids = model.encode("What is gout?", 64, "direct")
    with torch.no_grad():
        a = model.model(input_ids=ids).logits
        b = base.model(input_ids=ids).logits
    assert model.adapter_path and "lora" in model.name
    assert not torch.allclose(a, b)  # same base weights + nonzero adapter => different outputs


# ---------------------------------------------------------------- generation + split
def test_modes_split_reasoning_from_answer(assets):
    m = HFLocalModel(hf_cfg(assets))
    script_generation(m)
    d = m.generate("What is gout?", max_new_tokens=64, reasoning_budget=64, mode="direct")
    t = m.generate("What is gout?", max_new_tokens=64, reasoning_budget=64, mode="thinking")
    assert d.mode == "direct" and not d.think_content and d.thinking_tokens == 0 and "<think>" not in d.text
    assert t.mode == "thinking" and t.think_content and t.thinking_tokens > 0
    assert d.text == t.text == "Answer text here."  # reasoning never in the answer text
    assert t.generated_tokens == t.thinking_tokens + t.answer_tokens
    assert d.finish_reason == t.finish_reason == "stop"


def test_truncated_while_thinking(assets):
    m = HFLocalModel(hf_cfg(assets))
    script_generation(m)
    t = m.generate("What is gout?", max_new_tokens=4, reasoning_budget=4, mode="thinking")
    assert t.finish_reason == "length" and t.text == "" and t.thinking_tokens == t.generated_tokens


def test_real_tiny_model_runs_both_modes(model):
    for mode in ("direct", "thinking"):
        g = model.generate("What is gout?", max_new_tokens=12, reasoning_budget=12, mode=mode)
        assert g.mode == mode and 0 < g.generated_tokens <= 12 and g.precision == "fp32"


# ---------------------------------------------------------------- router -> mode -> result
def test_pipeline_router_chooses_mode_before_encoding(assets, cfg, tmp_path, monkeypatch):
    from medipredict.pipeline import Pipeline

    rule = tmp_path / "rule.json"
    rule.write_text(json.dumps({"conditions": [{"feature": "numbers", "threshold": 2}]}))
    c = copy.deepcopy(cfg)
    c["precision"]["standard"] = "fp32"
    c["thinking_router"] = {"rule": str(rule), "thinking_max_new_tokens": 48}
    m = HFLocalModel(hf_cfg(assets))
    script_generation(m)
    order = []
    orig_encode = m.encode
    monkeypatch.setattr(m, "encode", lambda *a, **k: (order.append(("encode", a[2] if len(a) > 2 else k.get("mode"))),
                                                      orig_encode(*a, **k))[1])
    p = Pipeline(c, model=m)

    hard = p.run("Calculate the dose: 5 mg/kg for a 70 kg adult?", "adaptive", "fp32", False)
    easy = p.run("What are the symptoms of gout?", "adaptive", "fp32", False)
    forced = p.run("What are the symptoms of gout?", "adaptive", "fp32", False, mode="thinking")
    assert hard.mode == "thinking" and "router: numbers >= 2" in hard.mode_reason
    assert easy.mode == "direct" and easy.mode_reason.startswith("router: no condition met")
    assert forced.mode == "thinking" and forced.mode_reason == "forced by caller"
    assert [o[1] for o in order] == ["thinking", "direct", "thinking"]  # encoded with the routed mode
    assert hard.final_attempt.budget >= 48 and hard.final_attempt.think_content
    assert not easy.final_attempt.think_content and easy.final_attempt.thinking_tokens == 0
    assert hard.router_s >= 0 and hard.to_dict()["mode"] == "thinking"


def test_models_without_modes_are_unchanged(pipeline):
    r = pipeline.run("Which organ produces insulin?", "adaptive", "fp32", False)
    assert r.mode == "" and r.mode_reason == "model has no thinking modes"


# ---------------------------------------------------------------- comparison script
def test_compare_same_adapter_both_modes(assets):
    cmp_ = _script("hf_mode_compare")
    m = HFLocalModel(hf_cfg(assets))
    script_generation(m)
    res = cmp_.run_compare(m, "What is gout?", 64, 2, GpuEnergyMeter(prefer=()), idle_s=0, log=lambda *a: None)
    assert res["direct_mode_think_free"]
    rows = res["rows"]
    assert [r["mode"] for r in rows] == ["direct", "thinking", "thinking", "direct"]  # alternating order
    s = res["summary"]
    assert s["direct"]["runs_with_think_content"] == 0 and s["thinking"]["runs_with_think_content"] == 2
    assert s["thinking"]["generated_tokens_mean"] > s["direct"]["generated_tokens_mean"]
    assert all(r["energy_label"] == "unavailable" and r["energy_wh"] is None for r in rows)  # no GPU here: not faked
    assert all("Step one" not in r["answer"] for r in rows)


def test_compare_flags_think_content_in_direct_mode(assets):
    cmp_ = _script("hf_mode_compare")
    m = HFLocalModel(hf_cfg(assets))
    script_generation(m, think_in_direct=True)
    res = cmp_.run_compare(m, "What is gout?", 64, 1, GpuEnergyMeter(prefer=()), idle_s=0, log=lambda *a: None)
    assert not res["direct_mode_think_free"]


def test_smoke_adapter_is_labeled_not_validated(assets, tmp_path):
    cmp_ = _script("hf_mode_compare")
    p = cmp_.adapter_provenance(str(assets / "run" / "adapter"))
    assert p["status"].startswith("SMOKE-TEST ADAPTER (20 optimizer steps") and "NOT" in p["status"]
    (tmp_path / "a").mkdir()
    assert "UNKNOWN PROVENANCE" in cmp_.adapter_provenance(str(tmp_path / "a"))["status"]
