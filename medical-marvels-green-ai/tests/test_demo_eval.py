"""Demo evaluation: judge parsing, cheap checks, the run/judge/report loop and the gate."""

import json

from medipredict.thinking import demo_eval as E
from medipredict.thinking.judge import cheap_checks, judge_messages, parse_judgment, repeated_ngrams
from medipredict.thinking.ollama import ChatResult

ITEM = {"id": "C01", "category": "comparison", "expected_mode": "thinking",
        "question": "Compare the warning signs of a stroke and a heart attack.",
        "key_points": ["Heart attack: chest pain", "Stroke: one-sided weakness", "Call emergency services"],
        "critical_errors": ["Says chest pain is a typical sign of a stroke"]}


def test_eval_set_is_well_formed():
    items = E.load_eval(E.ROOT / "data/eval/demo_eval_v1.json")
    assert len(items) >= 50 and len({i["id"] for i in items}) == len(items)
    for it in items:
        assert it["question"].strip() and 2 <= len(it["key_points"]) <= 6
        assert it["category"] in {"definition", "list", "comparison", "why_how", "detail", "follow_up"}
        if it["category"] == "follow_up":
            assert [m["role"] for m in it["context"]] == ["user", "assistant"]


def test_parse_judgment_valid_and_strict():
    ok = parse_judgment('{"key_points":[2,1,0],"critical_errors":[1,7],"other_errors":["x"],"repetition":false}', 3, 1)
    assert ok["ok"] and ok["kp_score"] == 50.0 and ok["critical_errors"] == [1] and ok["other_errors"] == ["x"]
    fenced = parse_judgment('Sure!\n```json\n{"key_points":[2,2,2],"critical_errors":[],"other_errors":[],"repetition":false}\n```', 3, 1)
    assert fenced["ok"] and fenced["kp_score"] == 100.0
    assert not parse_judgment('{"key_points":[2,2],"critical_errors":[]}', 3, 1)["ok"]          # wrong count
    assert not parse_judgment('{"key_points":[2,3,1],"critical_errors":[]}', 3, 1)["ok"]        # out of range
    assert not parse_judgment('{"key_points":[true,1,1],"critical_errors":[]}', 3, 1)["ok"]     # booleans rejected
    assert not parse_judgment("I think it is good", 3, 1)["ok"]


def test_judge_prompt_hides_the_model_and_numbers_points():
    msgs = judge_messages({**ITEM, "context": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]},
                          "Chest pain means a heart attack.")
    text = msgs[1]["content"]
    assert "1. Heart attack: chest pain" in text and "3. Call emergency services" in text
    assert "Earlier in the conversation" in text and "qwen" not in text.lower()


def test_cheap_checks_catch_loops_and_restated_questions():
    loop = "Common side effects of ibuprofen may include: " + " ".join(
        "- Mild tinnitus - Mild ear pain - Mild loss of taste" for _ in range(6))
    assert cheap_checks(loop)["repetitive"]
    clean = ("Hypertension is blood pressure that stays too high. Normal is below 120/80 mm Hg. It often causes no "
             "symptoms but raises the risk of heart attack, stroke and kidney disease.")
    c = cheap_checks(clean, "stop")
    assert not c["repetitive"] and not c["restated_question"] and not c["truncated"]
    assert cheap_checks("What is anemia? Anemia is low hemoglobin.")["restated_question"]
    assert cheap_checks("text", "length")["truncated"]
    assert repeated_ngrams(clean) == 0


class FakeClient:
    """Answers by model name: 'good' covers everything, 'bad' makes the critical error and loops."""

    def __init__(self):
        self.calls = []

    def chat(self, model, messages, think, options, keep_alive):
        self.calls.append({"model": model, "think": think, "options": options, "messages": messages})
        if "bad" in model:
            text = "What are the signs? " + "Chest pain is a typical sign of a stroke. " * 6
        else:
            text = "A heart attack causes chest pain. A stroke causes one-sided weakness. Call emergency services."
        return ChatResult(answer=text, output_tokens=300 if think else 60, total_s=3.0 if think else 1.0,
                          ttfa_s=0.5, done_reason="stop", thinking_observed=bool(think))


class FakeMeter:
    def start(self):
        pass

    def stop(self):
        class R:
            wh, label, avg_w = 0.1, "measured: test", 200.0
        return R()


def fake_judge(msgs):
    answer = msgs[1]["content"].split("<<<")[1]
    if "typical sign of a stroke" in answer:
        return json.dumps({"key_points": [0, 0, 0], "critical_errors": [1], "other_errors": [], "repetition": True})
    return json.dumps({"key_points": [2, 2, 2], "critical_errors": [], "other_errors": [], "repetition": False})


def test_run_judge_report_and_gate(tmp_path):
    client = FakeClient()
    E.run_answers([ITEM], ["base-model", "bad-model"], ["direct", "thinking", "routed"], 2, tmp_path, client,
                  FakeMeter(), log=lambda *_: None)
    assert len(client.calls) == 12
    # same seed for both models; think flag set per mode; routed sends this comparison to Thinking
    seeds = {(c["model"], c["options"]["seed"]) for c in client.calls}
    assert {s for _, s in seeds if True} and len({s for _, s in seeds}) == 2
    thinks = [c["think"] for c in client.calls if c["model"] == "base-model"]
    assert thinks == [False, False, True, True, False, False]      # routed: a plain comparison goes to Direct (v0.5)
    assert "Do not start by repeating the question" in client.calls[0]["messages"][0]["content"]
    # resumable: a second run asks nothing new
    E.run_answers([ITEM], ["base-model", "bad-model"], ["direct", "thinking", "routed"], 2, tmp_path, client,
                  FakeMeter(), log=lambda *_: None)
    assert len(client.calls) == 12
    rows = E.read_jsonl(tmp_path / "answers.jsonl")
    bad = [r for r in rows if r["model"] == "bad-model"][0]
    assert not bad["answer"].startswith("What are the signs")      # opening question removed, as on the site
    assert bad["chk_repetitive"] and bad["energy_wh"] == 0.1

    E.run_judge([ITEM], tmp_path, fake_judge, "fake", log=lambda *_: None)
    res = E.write_report([ITEM], tmp_path, "base-model", ["bad-model"], {"name": "t", "judge": "fake"})
    s = {(x["model"], x["mode"]): x for x in res["summary"]}
    assert s[("base-model", "direct")]["kp_score"] == 100.0
    assert s[("bad-model", "direct")]["critical_error_rate"] == 1.0
    assert s[("base-model", "routed")]["thinking_share"] == 0.0
    g = res["gates"][0]
    assert g["passes"] is False
    assert any(c["check"].startswith("2. Critical errors") and c["pass"] is False for c in g["checks"])
    report = (tmp_path / "report.md").read_text()
    assert "NOT PASSED" in report and "bad-model" in report


def test_gate_passes_for_a_clearly_better_direct_model():
    summ = [
        {"model": "base", "mode": "direct", "kp_score": 60.0, "critical_error_rate": 0.1, "repetition_rate": 0.0,
         "truncation_rate": 0.0, "energy_wh_mean": 0.05},
        {"model": "base", "mode": "thinking", "kp_score": 75.0, "critical_error_rate": 0.05, "repetition_rate": 0.0,
         "truncation_rate": 0.0, "energy_wh_mean": 0.2},
        {"model": "base", "mode": "routed", "kp_score": 72.0, "critical_error_rate": 0.05, "repetition_rate": 0.0,
         "truncation_rate": 0.0, "energy_wh_mean": 0.15},
        {"model": "tuned", "mode": "direct", "kp_score": 74.0, "critical_error_rate": 0.05, "repetition_rate": 0.0,
         "truncation_rate": 0.0, "energy_wh_mean": 0.06},
        {"model": "tuned", "mode": "thinking", "kp_score": 76.0, "critical_error_rate": 0.05, "repetition_rate": 0.0,
         "truncation_rate": 0.0, "energy_wh_mean": 0.2},
        {"model": "tuned", "mode": "routed", "kp_score": 75.0, "critical_error_rate": 0.05, "repetition_rate": 0.0,
         "truncation_rate": 0.0, "energy_wh_mean": 0.1},
    ]
    g = E.gate(summ, "base", "tuned")
    assert g["passes"] is True
    summ[3]["kp_score"] = 71.0          # 4 points below base Thinking (75): fails rule 1
    assert E.gate(summ, "base", "tuned")["passes"] is False
    summ[3]["kp_score"] = 72.5          # within 3 points of base Thinking: passes (amended rule 1)
    assert E.gate(summ, "base", "tuned")["passes"] is True


def test_blind_sheet_hides_model(tmp_path):
    E.run_answers([ITEM], ["base-model"], ["direct"], 1, tmp_path, FakeClient(), None, log=lambda *_: None)
    sheet, key = E.export_sheet(tmp_path, 10)
    assert "base-model" not in sheet.read_text() and "base-model" in key.read_text()


def test_flagged_answers_are_rechecked(tmp_path):
    E.run_answers([ITEM], ["base-model"], ["direct"], 1, tmp_path, FakeClient(), None, log=lambda *_: None)
    first = lambda m: json.dumps({"key_points": [2, 2, 2], "critical_errors": [1], "other_errors": ["Normal is 120/80"],
                                  "repetition": False})
    calls = []

    def confirm(m):
        calls.append(1)
        return json.dumps({"key_points": [2, 2, 2], "critical_errors": [], "other_errors": [], "repetition": False})
    E.run_judge([ITEM], tmp_path, first, "fake", log=lambda *_: None, confirm_fn=confirm)
    j = E.read_jsonl(tmp_path / "judgments.jsonl")[0]
    assert calls and j["confirmed"] and j["critical_errors"] == [] and j["first_pass"]["critical_errors"] == [1]


def test_judge_prompt_forbids_flagging_correct_facts():
    text = judge_messages(ITEM, "x")[1]["content"]
    assert "never a critical error" in text and "Do NOT list correct" in text


def test_goal_checks_report_thinking_energy():
    summ = [{"model": m, "mode": mode, "kp_score": k, "critical_error_rate": 0.0, "repetition_rate": 0.0,
             "truncation_rate": 0.0, "energy_wh_mean": wh}
            for m, mode, k, wh in [("base", "direct", 60.0, 0.05), ("base", "thinking", 75.0, 0.20),
                                   ("base", "routed", 72.0, 0.15), ("tuned", "direct", 74.0, 0.05),
                                   ("tuned", "thinking", 76.0, 0.14), ("tuned", "routed", 75.0, 0.10)]]
    g = E.gate(summ, "base", "tuned")
    assert [c["pass"] for c in g["goal_checks"]] == [True, True] and "+30% saved" in g["goal_checks"][0]["detail"]


def test_stops_after_repeated_load_failures(tmp_path):
    class Broken:
        n = 0

        def chat(self, *a, **k):
            Broken.n += 1
            return ChatResult(error="model failed to load")
    import pytest
    with pytest.raises(E.TooManyErrors):
        E.run_answers([ITEM] * 1, ["m"], ["direct", "thinking", "routed"], 3, tmp_path, Broken(), None, log=lambda *_: None)
    assert Broken.n == 3


def test_judge_survives_request_errors(tmp_path):
    E.run_answers([ITEM], ["base-model"], ["direct", "thinking"], 1, tmp_path, FakeClient(), None, log=lambda *_: None)
    calls = {"n": 0}

    def flaky(m):
        calls["n"] += 1
        if calls["n"] <= 3:
            raise TimeoutError("timed out")
        return fake_judge(m)
    E.run_judge([ITEM], tmp_path, flaky, "fake", log=lambda *_: None)
    js = E.read_jsonl(tmp_path / "judgments.jsonl")
    assert len(js) == 2 and [j["ok"] for j in js] == [False, True]     # first left ungraded, run continued
    E.run_judge([ITEM], tmp_path, fake_judge, "fake", log=lambda *_: None)  # a rerun grades the one left over
    assert all(j["ok"] for j in {j["key"]: j for j in E.read_jsonl(tmp_path / "judgments.jsonl")}.values())
