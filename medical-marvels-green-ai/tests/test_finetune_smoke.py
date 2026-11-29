"""End-to-end smoke test of train -> merge -> deploy on a tiny random model (CPU, offline).

Skipped automatically when torch/transformers/peft are not installed.
"""

import copy

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from medipredict.config import load_config, load_json  # noqa: E402
from medipredict.finetune.data import read_jsonl  # noqa: E402
from medipredict.finetune.trainer import IGNORE, encode_example, merge_adapter, train  # noqa: E402
from medipredict.pipeline import Pipeline  # noqa: E402
from tiny_assets import build_tiny_model, write_fake_medquad  # noqa: E402


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    import importlib.util
    from pathlib import Path

    root = tmp_path_factory.mktemp("ft")
    write_fake_medquad(root / "MedQuAD")
    build_tiny_model(root / "tiny")
    ft = load_json("configs/finetune_qwen05b_medquad.json")
    ft["output_dir"], ft["merged_model_dir"] = str(root / "run"), str(root / "merged")
    ft["model"].update(base_model=str(root / "tiny"), allow_download=False, device="cpu")
    ft["data"].update(source={"kind": "xml", "path": str(root / "MedQuAD")}, prepared_dir=str(root / "prep"),
                      val_frac=0.2, test_frac=0.2, n_eval_prompts=4, min_answer_words=5)
    ft["training"].update(max_steps=3, per_device_batch_size=2, gradient_accumulation_steps=1,
                          logging_steps=1, eval_steps=3, max_seq_len=512)
    spec = importlib.util.spec_from_file_location("prep", Path("scripts/prepare_medquad.py").resolve())
    prep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prep)
    prep.prepare(ft, load_config())
    return root, ft


def test_labels_mask_prompt_and_end_with_eos(assets):
    from transformers import AutoTokenizer

    root, _ = assets
    tok = AutoTokenizer.from_pretrained(str(root / "tiny"))
    ex = read_jsonl(root / "prep" / "train.jsonl")[0]
    enc = encode_example(tok, ex, 512)
    target = [t for t in enc["labels"] if t != IGNORE]
    assert enc["labels"][0] == IGNORE and target[-1] == tok.eos_token_id
    assert tok.decode(target, skip_special_tokens=True).startswith("Answer:")
    assert encode_example(tok, ex, 20) is None  # too long -> skipped, never cut mid-answer


def test_train_merge_and_deploy(assets, cfg):
    root, ft = assets
    summary = train(copy.deepcopy(ft), cfg["measurement"])
    assert (root / "run" / "adapter" / "adapter_config.json").exists()
    assert summary["trainable_params"] > 0 and summary["train_examples"] > 0
    assert summary["training_energy"]["energy_label"] in ("measured", "estimated")

    merge_adapter(ft["model"]["base_model"], str(root / "run" / "adapter"), str(root / "merged"), dtype="fp32")
    deploy = copy.deepcopy(cfg)
    deploy["model"] = {"backend": "hf", "hf": {"model_id": str(root / "merged"), "local_files_only": True,
                                               "device": "cpu", "initial_precision": "fp32"}}
    deploy["budget"].update(fixed_budget=24, tier_budgets={"low": 8, "medium": 16, "high": 24},
                            conservative_budget=24, retry_budget=32)
    pipe = Pipeline(deploy)
    assert "int8" in pipe.model.supported_precisions()
    for precision in ("fp32", "int8"):
        r = pipe.run("What are the symptoms of Gout?", "adaptive", precision, True)
        assert r.outcome in ("verified", "verified_after_retry", "fallback_safe_message")
        assert r.measurement.energy_label in ("measured", "estimated")
        assert 0 < r.total_generated_tokens <= 8 + 32
