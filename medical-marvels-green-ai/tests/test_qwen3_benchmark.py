"""Quick/thinking benchmark against a fake Ollama (CPU only; no real model or GPU)."""

import csv
import json
import os
import stat

import pytest

from fake_ollama import FAKE_SMI, REASONING, FakeOllama
from medipredict.thinking.benchmark import read_results, run_benchmark
from medipredict.thinking.gpu import GpuEnergyMeter
from medipredict.thinking.ollama import OllamaClient, ThinkStripper
from medipredict.thinking.prompts import SYSTEM_PROMPT
from medipredict.thinking.router import Condition, RoutingRule

OPTS = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "seed": 42, "num_ctx": 8192}


def cfg(url):
    return {"ollama_url": url, "model": "qwen3:8b", "num_predict": 512, "sampling": OPTS, "repeats": 2,
            "shuffle_seed": 1, "cooldown_s": 0, "energy": {"idle_measure_s": 0.2}}


def items():
    return [
        {"id": "Q1", "question": "Which vitamin deficiency causes scurvy?", "choices": ["Vit A", "Vit C", "Vit D", "Vit K"],
         "answer_letter": "B"},
        {"id": "Q2", "question": "[HARD] Calculate the dose for 2 patients of 70 kg at 5 mg/kg?",
         "choices": ["350", "700", "35", "70"], "answer_letter": "B"},
        {"id": "Q3", "question": "[INLINE] Explain why insulin lowers glucose.", "key_facts": [["sentence"]]},
        {"id": "Q4", "question": "[TRUNC] What is anemia?"},
    ]


@pytest.fixture()
def fake_smi(tmp_path):
    p = tmp_path / "nvidia-smi"
    p.write_text(FAKE_SMI)
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


# ---------------------------------------------------------------- stripping
@pytest.mark.parametrize("chunks", [
    ["<think>abc</think>Hello"],
    ["<th", "ink>a", "bc</th", "ink>Hel", "lo"],
    ["<", "t", "h", "i", "n", "k", ">", "abc", "<", "/", "think", ">", "Hello"],
])
def test_think_stripper_handles_split_tags(chunks):
    s = ThinkStripper()
    out = "".join(s.feed(c) for c in chunks) + s.flush()
    assert out == "Hello" and s.nonblank_chars == 3


def test_think_stripper_keeps_lone_angle_brackets():
    s = ThinkStripper()
    assert s.feed("a < b and c <t") + s.flush() == "a < b and c <t"


# ---------------------------------------------------------------- client
def test_client_modes_and_no_reasoning_text():
    with FakeOllama() as f:
        c = OllamaClient(f.url)
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "What is X?"}]
        on = c.chat("qwen3:8b", msgs, True, OPTS)
        off = c.chat("qwen3:8b", msgs, False, OPTS)
        assert f.requests[0]["think"] is True and f.requests[1]["think"] is False
        assert f.requests[0]["options"] == f.requests[1]["options"] == OPTS
        assert f.requests[0]["messages"] == f.requests[1]["messages"]
    assert on.thinking_observed and on.thinking_via == "field" and on.thinking_chars == len(REASONING)
    assert not off.thinking_observed
    assert "SECRET" not in on.answer and on.answer.startswith("B.")
    assert on.ttfa_s is not None and on.ttfa_s <= on.total_s
    assert on.output_tokens > off.output_tokens and on.done_reason == "stop"


def test_client_inline_empty_error_and_truncation():
    with FakeOllama() as f:
        c = OllamaClient(f.url)
        m = lambda q: [{"role": "user", "content": q}]  # noqa: E731
        inline = c.chat("qwen3:8b", m("[INLINE] q"), True, OPTS)
        empty = c.chat("qwen3:8b", m("[EMPTYTHINK] q"), False, OPTS)
        err = c.chat("qwen3:8b", m("[ERROR] q"), False, OPTS)
        trunc = c.chat("qwen3:8b", m("[TRUNC] q"), False, OPTS)
    assert inline.thinking_via == "inline_tags" and "SECRET" not in inline.answer and inline.answer.startswith("B.")
    assert not empty.thinking_observed and empty.empty_think_block and empty.answer.startswith("B.")
    assert err.error == "simulated failure" and err.answer == ""
    assert trunc.done_reason == "length"


# ---------------------------------------------------------------- end to end
def test_benchmark_end_to_end(tmp_path, fake_smi):
    rule = RoutingRule([Condition("calc_terms", 1)])
    with FakeOllama() as f:
        meter = GpuEnergyMeter(prefer=("nvidia-smi",), interval_s=0.02, smi_exe=fake_smi)
        res = run_benchmark(cfg(f.url), items(), "unit", ["quick", "thinking", "auto"], tmp_path,
                            meter=meter, rule=rule, log=lambda *a: None)
        # warm-up both modes + 4 questions x 3 conditions x 2 repeats
        assert len(f.requests) == 2 + 4 * 3 * 2
        chats = f.requests[2:]
        assert len({json.dumps(r["options"], sort_keys=True) for r in chats}) == 1
        assert all(r["messages"][0]["content"] == SYSTEM_PROMPT and len(r["messages"]) == 2 for r in chats)
    raw = (tmp_path / "results.csv").read_text()
    assert "SECRET_REASONING" not in raw
    for fn in os.listdir(tmp_path):
        assert "SECRET_REASONING" not in (tmp_path / fn).read_text(errors="ignore"), fn
    rows, meta, _ = read_results(tmp_path)
    assert meta["gpu"]["energy_method"] == "estimated: nvidia-smi power samples"
    by = {(r["condition"], r["question_id"], r["repeat"]): r for r in rows}
    assert by[("quick", "Q2", 0)]["score"] == 0.0 and by[("thinking", "Q2", 0)]["score"] == 1.0
    assert by[("auto", "Q2", 0)]["think_requested"] and "calc_terms" in by[("auto", "Q2", 0)]["route_reason"]
    assert not by[("auto", "Q1", 0)]["think_requested"]
    assert "truncated" in by[("quick", "Q4", 0)]["flags"]
    assert by[("quick", "Q4", 0)]["score"] is None  # no answer key: ungraded, never "correct"
    for r in rows:
        assert r["energy_wh"] is not None and r["energy_wh"] > 0 and r["ttfa_s"] <= r["total_s"]
        assert r["thinking_observed"] == r["think_requested"]
    summary = list(csv.DictReader(open(tmp_path / "summary.csv")))
    assert [s["condition"] for s in summary] == ["quick", "thinking", "auto"]
    report = (tmp_path / "report.md").read_text()
    assert "Auto routing decisions" in report and "Quick was better than thinking" in report


def test_refuses_model_without_thinking(tmp_path):
    with FakeOllama(capabilities=["completion"]) as f:
        with pytest.raises(RuntimeError, match="thinking"):
            run_benchmark(cfg(f.url), items()[:1], "unit", ["quick", "thinking"], tmp_path,
                          meter=GpuEnergyMeter(prefer=()), log=lambda *a: None)


def test_energy_unavailable_is_labeled(tmp_path):
    with FakeOllama() as f:
        c = cfg(f.url)
        c["repeats"] = 1
        run_benchmark(c, items()[:1], "unit", ["quick"], tmp_path, meter=GpuEnergyMeter(prefer=()), log=lambda *a: None)
    rows, _, _ = read_results(tmp_path)
    assert rows[0]["energy_wh"] is None and rows[0]["energy_label"] == "unavailable"
