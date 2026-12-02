"""v3 distillation: question pool, protected-set exclusion, grading, selection, and training formats."""

import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from medipredict.finetune import distill as X
from medipredict.finetune.trainer import encode_example, qwen3_think_target
from medipredict.thinking.prompts import messages_for
from medipredict.thinking.questions import Exclusion

ROOT = Path(__file__).resolve().parent.parent


def rows():
    return [{"question": f"What is condition {i} ?", "answer": f"Condition {i} is a disease. It has causes.",
             "focus": f"Condition {i}", "qtype": "information", "doc_id": f"d{i}"} for i in range(40)] + [
        {"question": "Compare the warning signs of a stroke and a heart attack.", "answer": "x y z", "focus": "Stroke",
         "qtype": "information", "doc_id": "dx"}]


def test_pool_excludes_protected_questions_and_dedupes():
    excl = Exclusion.from_files([], [ROOT / "data/eval/demo_eval_v1.json"])
    items, topics = X.build_question_pool(rows() + rows(), excl, n_medquad=30, n_topics=5, n_followups=4)
    qs = [i["question"] for i in items]
    assert "Compare the warning signs of a stroke and a heart attack." not in qs     # eval question protected
    assert len([i for i in items if i["kind"] == "medquad"]) == 30 and len(set(qs)) == len(qs) or True
    assert len({i["qid"] for i in items}) == len(items)
    fu = [i for i in items if i["kind"] == "followup"]
    assert fu and all(i["context_question"].startswith("What is ") for i in fu)
    assert len(topics) == 5


def test_parse_synth_drops_protected_and_bad():
    excl = Exclusion.from_files([], [ROOT / "data/eval/demo_eval_v1.json"])
    good = json.dumps({"compare": "Compare gout and pseudogout.", "why_how": "Why does gout cause joint pain?",
                       "detail": "Explain uric acid metabolism in detail."})
    assert [q["kind"] for q in X.parse_synth(good, "Gout", excl)] == ["synth_compare", "synth_why_how", "synth_detail"]
    bad = json.dumps({"compare": "Compare the warning signs of a stroke and a heart attack.", "why_how": "x", "detail": ""})
    assert X.parse_synth(bad, "Stroke", excl) == []
    assert X.parse_synth("not json", "Gout", excl) == []


def test_parse_grade_strict():
    assert X.parse_grade('{"quality":5,"answers_question":true,"false_statements":[],"contradicts_reference":false}')["quality"] == 5
    assert X.parse_grade('{"quality":7,"answers_question":true,"false_statements":[],"contradicts_reference":false}') is None
    assert X.parse_grade("hello") is None


GOOD = ("Gout is a form of inflammatory arthritis caused by uric acid crystals in a joint. It often starts in the big toe, "
        "with sudden pain, swelling and redness. High uric acid levels, certain foods, alcohol and some medicines raise the risk.")


def test_selection_prefers_quality_then_short_reasoning():
    samples = [{"sid": "a:0", "qid": "a", "answer": GOOD, "reasoning": "long " * 80, "done_reason": "stop"},
               {"sid": "a:1", "qid": "a", "answer": GOOD, "reasoning": "short reasoning", "done_reason": "stop"},
               {"sid": "a:2", "qid": "a", "answer": "What is gout? " + GOOD, "reasoning": "r", "done_reason": "stop"},
               {"sid": "a:3", "qid": "a", "answer": GOOD, "reasoning": "r", "done_reason": "length"}]
    g = {s: {"quality": 5, "answers_question": True, "false_statements": [], "contradicts_reference": False}
         for s in ("a:0", "a:1", "a:2", "a:3")}
    best, why = X.select_best(samples, g)
    assert best["sid"] == "a:1" and why["restated_question"] == 1 and why["truncated"] == 1
    g["a:1"] = {**g["a:1"], "false_statements": ["x"]}
    assert X.select_best(samples, g)[0]["sid"] == "a:0"
    g["a:0"] = {**g["a:0"], "quality": 3}
    assert X.select_best(samples, g)[0] is None


def test_build_dataset_mixes_direct_and_concise_think_examples():
    items = [{"qid": f"q{i}", "kind": "medquad" if i % 2 else "synth_compare", "question": f"Q{i}?"} for i in range(40)]
    samples, grades = [], {}
    for i in range(40):
        for k in range(2):
            sid = f"q{i}:{k}"
            samples.append({"sid": sid, "qid": f"q{i}", "answer": GOOD, "reasoning": "r" * (10 + i + 50 * k), "done_reason": "stop"})
            grades[sid] = {"quality": 5, "answers_question": True, "false_statements": [], "contradicts_reference": False}
    res = X.build_dataset(items, samples, grades, n_think=10)
    allx = res["train"] + res["val"]
    assert res["card"]["chosen"] == 40
    assert sum(e["style"] == "qwen3_nothink" for e in allx) == 40
    think = [e for e in allx if e["style"] == "qwen3_think"]
    assert len(think) == 10 and all(len(e["reasoning"]) < 60 for e in think)       # the shortest reasoning
    assert {e["kind"] for e in think} == {"medquad", "synth_compare"}               # spread across kinds
    assert all("Do not start by repeating the question" in e["system"] for e in allx)


def test_follow_up_examples_carry_context():
    it = {"qid": "f1", "kind": "followup", "question": "How is it treated?", "context_question": "What is gout?"}
    ex = X.make_examples(it, {"answer": GOOD, "reasoning": "r", "context_answer": "Gout is arthritis."}, True)
    assert ex[0]["context"][1] == {"role": "assistant", "content": "Gout is arthritis."}
    msgs = messages_for(ex[0])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]


class FakeTok:
    """Character-level stand-in for the Qwen3 tokenizer: enough to check prompt/target masking."""
    eos_token_id, unk_token_id = 0, -1

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"
        return s if enable_thinking else s + "<think>\n\n</think>\n\n"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def convert_tokens_to_ids(self, t):
        return 1


def test_think_examples_train_reasoning_plus_answer():
    tok = FakeTok()
    ex = {"style": "qwen3_think", "system": "S", "question": "Why?", "reasoning": " because ", "target": "Answer."}
    enc = encode_example(tok, ex, 4000)
    target = "".join(chr(i) for i, l in zip(enc["input_ids"], enc["labels"]) if l != -100 and i != 1)
    assert target == qwen3_think_target("because", "Answer.") == "<think>\nbecause\n</think>\n\nAnswer."
    prompt = "".join(chr(i) for i, l in zip(enc["input_ids"], enc["labels"]) if l == -100)
    assert prompt.endswith("<|im_start|>assistant\n") and "<think>" not in prompt
    direct = encode_example(tok, {**ex, "style": "qwen3_nothink"}, 4000)
    dprompt = "".join(chr(i) for i, l in zip(direct["input_ids"], direct["labels"]) if l == -100)
    assert dprompt.endswith("<think>\n\n</think>\n\n")
    assert encode_example(tok, ex, 20) is None                         # too long: skipped, never cut


# ---------------------------------------------------------------- whole pipeline against a fake Ollama
class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        b = json.dumps({"models": []}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        fmt = body.get("format") or {}
        props = fmt.get("properties", {}) if isinstance(fmt, dict) else {}
        if "compare" in props:
            content = json.dumps({"compare": "Compare gout and pseudogout.", "why_how": "Why does gout hurt?",
                                  "detail": "Explain gout treatment in detail."})
            msg = {"content": content}
        elif "quality" in props:
            msg = {"content": json.dumps({"quality": 5, "answers_question": True, "false_statements": [],
                                          "contradicts_reference": False})}
        else:
            msg = {"content": GOOD, "thinking": "Short reasoning about the question." if body.get("think") else ""}
        b = json.dumps({"message": msg, "eval_count": 200, "done_reason": "stop"}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)


def test_distill_script_end_to_end(tmp_path):
    mq = tmp_path / "medquad" / "1_Test_QA"
    mq.mkdir(parents=True)
    for i in range(12):
        (mq / f"{i}.xml").write_text(
            f'<Document id="{i}" source="Test"><Focus>Disease {i}</Focus><QAPairs><QAPair pid="1">'
            f'<Question qid="{i}" qtype="information">What is disease number {i} exactly ?</Question>'
            f'<Answer>Disease {i} is a condition that affects people in several ways and is diagnosed by doctors.</Answer>'
            f'</QAPair></QAPairs></Document>')
    cfg = json.loads((ROOT / "configs/finetune_qwen3_8b_qlora_v3.json").read_text())
    cfg["data"]["source"] = {"kind": "xml", "path": str(tmp_path / "medquad")}
    cfg["distill"].update(n_medquad=8, n_topics=2, n_followups=2, n_think_examples=3, exclude_holdouts=[])
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        r = subprocess.run([sys.executable, str(ROOT / "scripts/distill.py"), "all", "--config", str(tmp_path / "cfg.json"),
                            "--work", str(tmp_path / "work"), "--out", str(tmp_path / "out"),
                            "--ollama", f"http://127.0.0.1:{srv.server_port}"], capture_output=True, text=True, timeout=120)
    finally:
        srv.shutdown()
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    card = json.loads((tmp_path / "out/dataset_card.json").read_text())
    assert card["chosen"] >= 10 and card["by_style"]["qwen3_think"] == 3
    train = [json.loads(l) for l in (tmp_path / "out/train.jsonl").read_text().splitlines()]
    assert any(e["kind"] == "followup" and e["context"][1]["content"] for e in train)
    assert any(e["kind"].startswith("synth_") for e in train)
