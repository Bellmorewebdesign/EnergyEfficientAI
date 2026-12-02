"""Demo chat router (v0.4), opening-question cleanup, and the v2 fine-tune format."""

import pytest

from medipredict.finetune import data as D
from medipredict.thinking.demo_router import LeadQuestionStripper, route_chat


def U(t):
    return {"role": "user", "content": t}


def A(t):
    return {"role": "assistant", "content": t}


@pytest.mark.parametrize("q,mode", [
    # reported on 1 Dec: these comparisons went to Direct under the v0.3 rule
    ("Compare the warning signs of a stroke and a heart attack.", "direct"),
    ("Compare the warning signs of a stroke and a heart attack. detail your responce", "thinking"),
    ("Compare the warning signs of a stroke and a heart attack. make your response long", "thinking"),
    ("What is the difference between type 1 and type 2 diabetes?", "direct"),
    ("Stroke vs heart attack", "direct"),
    ("Compare asthma and COPD, and explain why they are treated differently.", "thinking"),
    ("Why does insulin lower blood sugar?", "thinking"),
    ("How does aspirin work?", "thinking"),
    ("Explain how vaccines work", "thinking"),
    ("A patient weighs 70 kg and the dose is 5 mg/kg. How much?", "thinking"),
    ("Tell me more about lupus", "thinking"),
    ("What is hypertension?", "direct"),
    ("What are its common symptoms?", "direct"),
    ("How long does the flu last?", "direct"),
    ("How is asthma diagnosed?", "direct"),
    ("List the symptoms of anemia.", "direct"),
])
def test_routes(q, mode):
    r = route_chat([U(q)])
    assert r["mode"] == mode
    assert r["reason"].startswith("Thinking:" if mode == "thinking" else "Direct:")


def test_detail_flag():
    r = route_chat([U("Compare X and Y. make your response long")])
    assert r["detail"] is True and r["mode"] == "thinking"
    assert route_chat([U("Compare X and Y.")])["detail"] is False


@pytest.mark.parametrize("follow", ["make your response long", "detail your response", "tell me more",
                                    "Can you make it longer?", "more detail please", "elaborate"])
def test_more_only_follow_up_reasks_previous_question(follow):
    msgs = [U("What is hypertension?"), A("Hypertension is high blood pressure."), U(follow)]
    r = route_chat(msgs)
    assert r["mode"] == "thinking" and r["detail"] is True
    assert r["messages"][-1]["content"].endswith("What is hypertension?")
    assert r["messages"][:-1] == msgs[:-1]          # history kept, only the last turn rewritten


def test_new_topic_follow_up_is_not_rewritten():
    msgs = [U("What is hypertension?"), A("..."), U("What are its common symptoms?")]
    assert route_chat(msgs)["messages"] is msgs


def run_stripper(text, step):
    s = LeadQuestionStripper()
    return "".join(s.feed(text[i:i + step]) for i in range(0, len(text), step)) + s.flush()


@pytest.mark.parametrize("step", [1, 3, 7, 1000])
@pytest.mark.parametrize("text,want", [
    ("What are the warning signs of a heart attack? Chest pain is common.", "Chest pain is common."),
    ("Summary : Anemia is low hemoglobin.", "Anemia is low hemoglobin."),
    ("Hypertension is high blood pressure.", "Hypertension is high blood pressure."),
    ("Anemia: low hemoglobin. More text.", "Anemia: low hemoglobin. More text."),
    ("What is X?", "What is X?"),                         # never empties an answer
])
def test_lead_question_stripper(text, want, step):
    assert run_stripper(text, step) == want


def test_v2_format_cleans_and_keeps_whole_sentences():
    r = {"doc_id": "d", "source": "s", "qtype": "symptoms", "question": "What are the symptoms of X ?",
         "answer": "What are the signs and symptoms of X? " + " ".join(f"Sentence number {i} is here." for i in range(10))}
    ex = D.format_example_qwen3_v2(r)
    assert not ex["target"].startswith("What")
    assert ex["target"].endswith(".") and "..." not in ex["target"]
    assert ex["target"].count(".") == 6
    assert "Do not start by repeating the question" in ex["system"]
    assert ex["style"] == "qwen3_nothink"


def test_v2_format_drops_too_short():
    r = {"doc_id": "d", "source": "s", "qtype": "q", "question": "What is X ?", "answer": "What is X? It is rare."}
    assert D.format_example_qwen3_v2(r) is None


@pytest.mark.parametrize("q,v05,dd,df", [
    ("Why does insulin lower blood sugar?", "thinking", "direct", "direct"),
    ("Explain how vaccines work", "thinking", "direct", "direct"),
    ("Explain in detail how the heart pumps blood.", "thinking", "thinking", "direct"),
    ("A patient weighs 70 kg and the dose is 5 mg/kg. How much?", "thinking", "thinking", "thinking"),
    ("What is anemia?", "direct", "direct", "direct"),
    ("Compare the flu and a cold.", "direct", "direct", "direct"),
])
def test_policies(q, v05, dd, df):
    for policy, want in (("v0.5", v05), ("direct-detail", dd), ("direct-first", df)):
        r = route_chat([U(q)], policy)
        assert r["mode"] == want, (policy, q)
        assert r["reason"].startswith("Thinking:" if want == "thinking" else "Direct:")
        assert "key" not in r


def test_detail_prompt_kept_when_policy_sends_detail_to_direct():
    r = route_chat([U("Explain in detail how the heart pumps blood.")], "direct-first")
    assert r["mode"] == "direct" and r["detail"] is True        # still gets the longer-answer instruction


def test_more_follow_up_under_direct_first():
    r = route_chat([U("What is gout?"), A("..."), U("tell me more")], "direct-first")
    assert r["mode"] == "direct" and r["detail"] and r["messages"][-1]["content"].endswith("What is gout?")


def test_bridge_sees_gpu_jobs(monkeypatch):
    import sys, types
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
    import bridge
    seen = []

    def fake_run(cmd, capture_output=True):
        seen.append(cmd[-1])
        return types.SimpleNamespace(returncode=0 if cmd[-1] == "scripts/distill.py" else 1)
    monkeypatch.setattr(bridge.subprocess, "run", fake_run)
    monkeypatch.setattr(bridge.shutil, "which", lambda x: "/usr/bin/pgrep")
    assert bridge.gpu_job_running(types.SimpleNamespace(training_lock=None)) == "distill.py"
    assert "scripts/train.py" in seen
