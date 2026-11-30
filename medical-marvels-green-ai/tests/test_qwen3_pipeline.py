"""Hold-out protection, router fitting, grading, Qwen3 training format, Ollama export (CPU only)."""

import copy
import csv
import importlib.util
import json
from pathlib import Path

import pytest

from medipredict.thinking.grading import (answer_flags, count_sentences, export_blind_sheet, import_blind_grades,
                                          parse_letter)
from medipredict.thinking.questions import Exclusion, HoldoutViolation, load_questions, register_holdout, verify_holdout
from medipredict.thinking.router import (Condition, DevOutcome, RoutingRule, baselines, evaluate, features, fit_rule,
                                         loocv)

ROOT = Path(__file__).resolve().parent.parent


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BASELINE = [{"id": f"B{i:02d}", "question": q} for i, q in enumerate([
    "What are the symptoms of Gout?", "Explain the mechanism of action of metformin.",
    "What is the first-line treatment for anaphylaxis?"], 1)]


@pytest.fixture()
def baseline_file(tmp_path):
    p = tmp_path / "baseline.json"
    p.write_text(json.dumps({"questions": BASELINE, "model": "qwen2.5:7b", "notes": "kept as-is"}))
    return p


# ---------------------------------------------------------------- hold-out
def test_register_copies_unchanged_and_verifies(tmp_path, baseline_file):
    m = register_holdout(baseline_file, tmp_path / "holdout", "base")
    copy_ = tmp_path / "holdout" / "baseline.json"
    assert copy_.read_bytes() == baseline_file.read_bytes() and m["n_questions"] == 3
    assert [q["id"] for q in verify_holdout(tmp_path / "holdout" / "manifest.json")] == ["B01", "B02", "B03"]
    copy_.write_text(copy_.read_text().replace("Gout", "Lupus"))
    with pytest.raises(HoldoutViolation):
        verify_holdout(tmp_path / "holdout" / "manifest.json")


def test_register_refuses_different_file(tmp_path, baseline_file):
    register_holdout(baseline_file, tmp_path / "h", "base")
    other = tmp_path / "other.json"
    other.write_text(json.dumps([{"question": "Different?"}]))
    with pytest.raises(HoldoutViolation):
        register_holdout(other, tmp_path / "h", "base")


def test_loader_formats(tmp_path):
    (tmp_path / "a.csv").write_text("question,options,cop,subject\nWhich?,\"[\"\"x\"\",\"\"y\"\"]\",1,Anatomy\n")
    (tmp_path / "b.txt").write_text("One?\nTwo?\n")
    a = load_questions(tmp_path / "a.csv")[0]
    assert a["choices"] == ["x", "y"] and a["answer_letter"] == "B" and a["category"] == "Anatomy"
    assert [q["question"] for q in load_questions(tmp_path / "b.txt")] == ["One?", "Two?"]


def test_exclusion_blocks_exact_and_near_duplicates():
    ex = Exclusion([q["question"] for q in BASELINE])
    assert ex.blocks("what are the SYMPTOMS of gout")
    assert ex.blocks("What are the symptoms of gout in adults?")
    assert not ex.blocks("What causes kidney stones?")


def test_medquad_prep_excludes_holdout(tmp_path, baseline_file):
    from medipredict.config import load_config, load_json
    from tiny_assets import write_fake_medquad

    register_holdout(baseline_file, tmp_path / "holdout", "base")
    write_fake_medquad(tmp_path / "mq")
    ft = load_json("configs/finetune_qwen3_8b_qlora.json")
    ft["data"].update(source={"kind": "xml", "path": str(tmp_path / "mq")}, prepared_dir=str(tmp_path / "prep"),
                      exclude_holdouts=[str(tmp_path / "holdout" / "manifest.json")], exclude_question_files=[],
                      val_frac=0.2, test_frac=0.2, n_eval_prompts=3, min_answer_words=5)
    card = _script("prepare_medquad").prepare(ft, load_config())
    assert card["dropped_protected_overlap"] >= 1  # "What are the symptoms of Gout?" is in the fake MedQuAD
    for split in ("train", "val", "test"):
        for line in (tmp_path / "prep" / f"{split}.jsonl").read_text().splitlines():
            ex = json.loads(line)
            assert not Exclusion([q["question"] for q in BASELINE]).blocks(ex["question"])
            assert ex["style"] == "qwen3_nothink" and count_sentences(ex["target"]) <= 3


def test_prep_requires_registered_holdout(tmp_path):
    from medipredict.config import load_config, load_json
    from tiny_assets import write_fake_medquad

    write_fake_medquad(tmp_path / "mq")
    ft = load_json("configs/finetune_qwen3_8b_qlora.json")
    ft["data"].update(source={"kind": "xml", "path": str(tmp_path / "mq")}, prepared_dir=str(tmp_path / "prep"),
                      exclude_holdouts=[str(tmp_path / "missing" / "manifest.json")])
    with pytest.raises(SystemExit):
        _script("prepare_medquad").prepare(ft, load_config())


# ---------------------------------------------------------------- router
def dev_set():
    out = []
    for i in range(12):
        hard = i % 3 == 0
        q = (f"Calculate the dose of drug {i} for a 70 kg adult at 5 mg/kg and explain why." if hard
             else f"What is condition number {i}?")
        out.append(DevOutcome({"id": f"D{i}", "question": q}, acc_quick=0.0 if hard else 1.0, acc_think=1.0,
                              wh_quick=0.10, wh_think=0.60, s_quick=2.0, s_think=12.0))
    return out


def test_features_and_reasons():
    f = features({"question": "Calculate 5 mg/kg for 70 kg. Why?", "choices": ["a", "b"]})
    assert f["calc_terms"] >= 1 and f["numbers"] == 2 and f["is_mcq"] == 1
    mode, reason = RoutingRule([Condition("numbers", 2)]).decide({"question": "Give 5 mg for 70 kg"})
    assert mode == "thinking" and "numbers >= 2" in reason
    mode, reason = RoutingRule([Condition("numbers", 2)]).decide({"question": "What is gout?"})
    assert mode == "quick" and "numbers=0" in reason


def test_fit_rule_saves_energy_without_losing_accuracy():
    dev = dev_set()
    base = baselines(dev)
    rule, ev = fit_rule(dev, tolerance=0.0)
    assert ev["accuracy"] == base["always_thinking"]["accuracy"] == 1.0
    assert ev["wh_per_answer"] < base["always_thinking"]["wh_per_answer"]
    assert 0 < ev["share_thinking"] < 1 and len(rule.conditions) == 1
    cv = loocv(dev)
    assert cv["folds"] == 12 and 0 <= cv["accuracy"] <= 1


def test_fit_rule_falls_back_to_always_thinking_when_needed():
    dev = [DevOutcome({"id": f"X{i}", "question": "Same words here?"}, 0.0, 1.0, 0.1, 0.5, 1, 5) for i in range(5)]
    dev += [DevOutcome({"id": f"Y{i}", "question": "Same words here?"}, 1.0, 1.0, 0.1, 0.5, 1, 5) for i in range(5)]
    rule, ev = fit_rule(dev)
    assert ev["accuracy"] == 1.0 and ev["share_thinking"] == 1.0


def test_router_fit_refuses_holdout_runs(tmp_path):
    (tmp_path / "results.csv").write_text("run_id\n")
    (tmp_path / "run_metadata.json").write_text(json.dumps({"question_set": "holdout:qwen25_7b_baseline"}))
    (tmp_path / "questions_used.json").write_text(json.dumps({"questions": []}))
    assert _script("qwen3_router_fit").main([str(tmp_path), "--out", str(tmp_path / "r.json")]) == 2


def test_rule_roundtrip(tmp_path):
    r = RoutingRule([Condition("numbers", 2.0), Condition("reasoning_cues", 1.0)], {"status": "x"})
    r.save(tmp_path / "r.json")
    r2 = RoutingRule.load(tmp_path / "r.json")
    assert r2.describe() == r.describe() and evaluate(r2, dev_set()) == evaluate(r, dev_set())


# ---------------------------------------------------------------- grading
def test_sentences_letters_flags():
    assert count_sentences("One. Two! Three? Four") == 4
    assert count_sentences("Dose is 2.5 mg. Done.") == 2
    assert parse_letter("B. Because") == "B" and parse_letter("(c) yes") == "C"
    assert parse_letter("Answer: D") == "D" and parse_letter("Because A") is None
    f = answer_flags("", "length", "", False, True)
    assert {"missing_answer", "truncated", "thinking_when_off"} <= set(f)
    assert "no_thinking_when_on" in answer_flags("A.", "stop", "", True, False)
    assert "over_3_sentences" in answer_flags("A. B. C. D.", "stop", "", False, False)


def test_blind_sheet_roundtrip(tmp_path):
    rows = [{"question_id": "Q1", "answer": "Same.", "answer_hash": "h1", "condition": "quick"},
            {"question_id": "Q1", "answer": "Same.", "answer_hash": "h1", "condition": "thinking"},
            {"question_id": "Q1", "answer": "Other.", "answer_hash": "h2", "condition": "auto"}]
    n = export_blind_sheet(rows, {"Q1": {"question": "Q?"}}, tmp_path / "s.csv", tmp_path / "k.csv")
    assert n == 2
    text = (tmp_path / "s.csv").read_text()
    assert "quick" not in text and "thinking" not in text and "auto" not in text
    lines = list(csv.DictReader(open(tmp_path / "s.csv")))
    for ln in lines:
        ln["grade (correct/partial/incorrect)"] = "correct" if ln["answer"] == "Same." else "partial"
    with open(tmp_path / "s.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(lines[0].keys()))
        w.writeheader()
        w.writerows(lines)
    assert import_blind_grades(tmp_path / "s.csv", tmp_path / "k.csv") == {"h1": 1.0, "h2": 0.5}


# ---------------------------------------------------------------- export
def test_modelfile_keeps_template_and_replaces_from():
    base = ('# Modelfile generated by "ollama show"\nFROM /blobs/sha256-abc\nTEMPLATE """{{ if .Thinking }}x{{ end }}"""\n'
            'PARAMETER temperature 0.6\nLICENSE """Apache"""\n')
    mf = _script("export_to_ollama").build_modelfile(base, "/m/tuned.gguf")
    assert "FROM /m/tuned.gguf" in mf and "sha256-abc" not in mf
    assert '{{ if .Thinking }}' in mf and "PARAMETER temperature 0.6" in mf
    with pytest.raises(ValueError):
        _script("export_to_ollama").build_modelfile("FROM a\n", "/x.gguf")


def test_export_rejects_overwriting_base(tmp_path):
    cfgp = tmp_path / "c.json"
    c = json.loads((ROOT / "configs/finetune_qwen3_8b_qlora.json").read_text())
    c["ollama"]["new_model"] = "qwen3:8b"
    cfgp.write_text(json.dumps(c))
    with pytest.raises(SystemExit):
        _script("export_to_ollama").main(["--config", str(cfgp), "--llama-cpp", str(tmp_path), "--dry-run"])


# ---------------------------------------------------------------- Qwen3 training format (tiny model)
def test_qwen3_template_check_and_smoke_training(tmp_path, cfg, baseline_file):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    from transformers import AutoTokenizer

    from medipredict.config import load_config, load_json
    from medipredict.finetune.trainer import IGNORE, TemplateError, check_qwen3_template, encode_example, train
    from tiny_assets import build_tiny_model, write_fake_medquad

    build_tiny_model(tmp_path / "q3", "qwen3")
    build_tiny_model(tmp_path / "q2", "qwen2")
    tok = AutoTokenizer.from_pretrained(str(tmp_path / "q3"))
    assert check_qwen3_template(tok)["full_turn_matches"]
    with pytest.raises(TemplateError):
        check_qwen3_template(AutoTokenizer.from_pretrained(str(tmp_path / "q2")))
    enc = encode_example(tok, {"style": "qwen3_nothink", "question": "What is gout?", "target": "Gout is arthritis."}, 512)
    labels = [t for t in enc["labels"] if t != IGNORE]
    assert tok.decode(labels) == "Gout is arthritis.<|im_end|>"
    assert tok.decode(enc["input_ids"]).count("<think>") == 1  # the empty non-thinking block, in the prompt only

    register_holdout(baseline_file, tmp_path / "holdout", "base")
    write_fake_medquad(tmp_path / "mq")
    ft = copy.deepcopy(load_json("configs/finetune_qwen3_8b_qlora.json"))
    ft["output_dir"] = str(tmp_path / "run")
    ft["model"].update(base_model=str(tmp_path / "q3"), allow_download=False, device="cpu")
    ft["data"].update(source={"kind": "xml", "path": str(tmp_path / "mq")}, prepared_dir=str(tmp_path / "prep"),
                      exclude_holdouts=[str(tmp_path / "holdout" / "manifest.json")], exclude_question_files=[],
                      val_frac=0.2, test_frac=0.2, n_eval_prompts=3, min_answer_words=5)
    ft["training"].update(max_steps=2, logging_steps=1, eval_steps=2, gradient_accumulation_steps=1)
    _script("prepare_medquad").prepare(ft, load_config())
    s = train(ft, cfg["measurement"])
    assert s["format"] == "qwen3_nothink" and s["chat_template_check"]["full_turn_matches"]
    assert s["per_device_batch_size"] == 1 and s["gradient_checkpointing"] is True
    assert s["qlora_4bit"] is False  # 4-bit needs CUDA + bitsandbytes: NOT exercised on CPU
    assert (tmp_path / "run" / "adapter" / "adapter_config.json").exists()
    assert s["lora_check"]["trainable_tensors"] == 2 * 2 * 7 and s["lora_check"]["base_frozen"]
    assert s["gradient_checks"]["all_ok"] and s["gradient_checks"]["optimizer_steps_checked"] == 2


def test_report_lists_thinking_that_cost_more_and_was_wrong():
    from medipredict.thinking.benchmark import render_report, summarize

    def row(cond, qid, wh, score):
        return {"condition": cond, "question_id": qid, "energy_wh": wh, "score": score, "score_method": "mcq",
                "total_s": 1.0, "think_requested": cond == "thinking", "flags": "", "error": "", "repeat": 0,
                "energy_wh_above_idle": None, "energy_label": "measured: NVML energy counter", "ttfa_s": 0.5,
                "output_tokens": 10, "router_s": 0.0, "thinking_observed": cond == "thinking"}
    rows = [row("quick", "Q1", 0.1, 1.0), row("thinking", "Q1", 0.9, 0.0),
            row("quick", "Q2", 0.1, 0.0), row("thinking", "Q2", 0.8, 1.0)]
    meta = {"run_id": "t", "model": "qwen3:8b", "gpu": {"gpu": "x", "energy_method": "m"}, "question_set": "s",
            "n_questions": 2, "repeats": 1, "options": {}}
    rep = render_report(rows, summarize(rows), meta, {})
    worse = rep.split("## Thinking used more energy and was still not fully correct")[1].split("##")[0]
    assert "| Q1 |" in worse and "| Q2 |" not in worse
    assert "* Q1: quick 1 vs thinking 0" in rep
