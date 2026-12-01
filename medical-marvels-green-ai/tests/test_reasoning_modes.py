"""Direct / Thinking reasoning modes: router choice, Qwen3 template switch, thinking split."""

from __future__ import annotations

import copy

import jinja2
import pytest

from medipredict.budget import BudgetSelector
from medipredict.complexity import ComplexityResult
from medipredict.config import load_config
from medipredict.models.base import GenerationOutput, LocalModel
from medipredict.models.hf_local import HFLocalModel, split_thinking
from medipredict.pipeline import Pipeline
from medipredict.risk import RiskLevel, RiskResult

REASONING = {"tiers": {"low": "direct", "medium": "direct", "high": "thinking", "conservative": "thinking"},
             "fixed_mode": "direct", "thinking_extra_tokens": 768}
BUDGET = {"fixed_budget": 256, "tier_budgets": {"low": 64, "medium": 160, "high": 288},
          "conservative_budget": 352, "retry_budget": 384, "escalate_near_threshold": False}


def cx(tier):
    return ComplexityResult(score={"low": 0.1, "medium": 0.4, "high": 0.8}[tier], tier=tier, near_threshold=False, features={})


def risk(conservative=False):
    level = RiskLevel.HIGH if conservative else RiskLevel.LOW
    return RiskResult(level=level, uncertain=False, matched_rules=[])


# ---------------------------------------------------------------- router
def test_router_picks_mode_by_tier_and_adds_thinking_allowance():
    sel = BudgetSelector({**BUDGET, "reasoning": REASONING})
    low = sel.select(cx("low"), risk(), "adaptive", False)
    assert (low.reasoning_mode, low.answer_budget, low.max_new_tokens) == ("direct", 64, 64)
    high = sel.select(cx("high"), risk(), "adaptive", False)
    assert (high.reasoning_mode, high.answer_budget, high.max_new_tokens) == ("thinking", 288, 288 + 768)
    cons = sel.select(cx("low"), risk(conservative=True), "adaptive", False)
    assert cons.reasoning_mode == "thinking" and cons.tier_used == "conservative"
    assert any("reasoning thinking" in r for r in cons.reasons)


def test_router_fixed_mode_and_override():
    sel = BudgetSelector({**BUDGET, "reasoning": REASONING})
    assert sel.select(cx("high"), risk(), "fixed", False).reasoning_mode == "direct"
    d = sel.select(cx("low"), risk(), "fixed", False, reasoning_override="thinking")
    assert d.reasoning_mode == "thinking" and d.max_new_tokens == 256 + 768


def test_no_reasoning_config_changes_nothing():
    sel = BudgetSelector(BUDGET)
    d = sel.select(cx("high"), risk(), "adaptive", False)
    assert d.reasoning_mode is None and d.max_new_tokens == d.answer_budget == 288


def test_bad_mode_in_config_is_rejected():
    with pytest.raises(ValueError):
        BudgetSelector({**BUDGET, "reasoning": {"tiers": {"low": "deep"}}})


# ---------------------------------------------------------------- text split
@pytest.mark.parametrize("text,thinking,answer", [
    ("<think>\nsteps here\n</think>\n\nAnswer: The pancreas.", "steps here", "Answer: The pancreas."),
    ("Answer: The pancreas.", "", "Answer: The pancreas."),
    ("<think>\nran out of tokens mid-thought", "ran out of tokens mid-thought", ""),
])
def test_split_thinking(text, thinking, answer):
    assert split_thinking(text) == (thinking, answer)


# ---------------------------------------------------------------- Qwen3-style template
QWEN3_LIKE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n"
    "{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}"
)


class FakeTok:
    """Word-level tokenizer with a Qwen3-like template; <think>/</think> are ordinary added tokens."""

    unk_token_id = 0

    def __init__(self, template=QWEN3_LIKE):
        self.chat_template = template
        self.vocab = {"<unk>": 0, "<think>": 1, "</think>": 2}
        self.inv = {v: k for k, v in self.vocab.items()}

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, **kw):
        kw.pop("return_tensors", None), kw.pop("return_dict", None)
        return jinja2.Template(self.chat_template).render(messages=messages, add_generation_prompt=add_generation_prompt, **kw)

    def convert_tokens_to_ids(self, tok):
        return self.vocab.get(tok, 0)

    def ids(self, words):
        out = []
        for w in words.split():
            if w not in self.vocab:
                self.vocab[w] = len(self.vocab)
                self.inv[self.vocab[w]] = w
            out.append(self.vocab[w])
        return out

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(self.inv[i] for i in ids)


def fake_hf(tok):
    m = object.__new__(HFLocalModel)
    m.tokenizer, m._precision = tok, "int4"
    return m


def test_template_switch_direct_and_thinking():
    m = fake_hf(FakeTok())
    assert m.supports_reasoning_modes()
    direct = m.render_prompt("Which organ produces insulin?", 64, "direct")
    thinking = m.render_prompt("Which organ produces insulin?", 64, "thinking")
    assert direct.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert thinking.endswith("<|im_start|>assistant\n")
    assert m.resolve_mode(None) == "thinking"  # Qwen3's own default


def test_model_without_switch_reports_default():
    m = fake_hf(FakeTok(template="{% for m in messages %}{{ m.content }}{% endfor %}"))
    assert not m.supports_reasoning_modes()
    assert m.resolve_mode("direct") == "default"
    assert "<think>" not in m.render_prompt("q", 64, "direct")


def test_package_splits_thinking_by_token():
    tok = FakeTok()
    m = fake_hf(tok)
    ids = [1] + tok.ids("insulin is made by beta cells") + [2] + tok.ids("Answer: The pancreas.")
    out = m._package(ids, prompt_tokens=20, finish="stop", mode="thinking")
    assert out.reasoning_mode == "thinking"
    assert out.thinking_tokens == 8 and out.answer_tokens == 3 and out.generated_tokens == 11
    assert out.text == "Answer: The pancreas." and "<think>" not in out.text
    assert out.thinking_text == "insulin is made by beta cells"


def test_package_direct_has_no_thinking():
    tok = FakeTok()
    out = fake_hf(tok)._package(tok.ids("Answer: The pancreas."), 20, "stop", "direct")
    assert out.reasoning_mode == "direct" and out.thinking_tokens == 0 and out.answer_tokens == 3


# ---------------------------------------------------------------- pipeline
class ModeModel(LocalModel):
    """Obeys the mode: Thinking writes a thinking block first, Direct doesn't."""

    name = "mode-model"

    def __init__(self):
        self.calls = []

    def supported_precisions(self):
        return ("fp32",)

    def set_precision(self, p):
        pass

    def weights_bytes(self):
        return 0

    def supports_reasoning_modes(self):
        return True

    def generate(self, prompt, max_new_tokens, reasoning_budget, reasoning_mode=None):
        self.calls.append((max_new_tokens, reasoning_budget, reasoning_mode))
        think = 40 if reasoning_mode == "thinking" else 0
        return GenerationOutput("Answer: The pancreas makes insulin.", 30, think + 6, "stop", "fp32",
                                reasoning_mode or "thinking", think, 6, "steps" if think else "")


def pipeline_cfg():
    cfg = copy.deepcopy(load_config("configs/default.json"))
    cfg["budget"]["reasoning"] = REASONING
    return cfg


def test_pipeline_runs_requested_mode_and_reports_it():
    model = ModeModel()
    pipe = Pipeline(pipeline_cfg(), model=model)
    d = pipe.run("Which organ produces insulin?", "fixed", "fp32", False, "direct")
    t = pipe.run("Which organ produces insulin?", "fixed", "fp32", False, "thinking")
    assert model.calls == [(256, 256, "direct"), (256 + 768, 256, "thinking")]
    assert d.reasoning_mode == "direct" and d.to_dict()["thinking_tokens"] == 0
    assert t.reasoning_mode == "thinking" and t.to_dict()["thinking_tokens"] == 40
    assert t.to_dict()["reasoning_mode"] == "thinking"
    assert "pancreas" in t.model_answer and "steps" not in t.answer


def test_pipeline_router_choice_in_adaptive_mode():
    model = ModeModel()
    pipe = Pipeline(pipeline_cfg(), model=model)
    simple = pipe.run("Which organ produces insulin?", "adaptive", "fp32", False)
    assert simple.budget.reasoning_mode == "direct" and model.calls[-1][2] == "direct"
    risky = pipe.run("My father has crushing chest pain, what should we do?", "adaptive", "fp32", False)
    assert risky.budget.reasoning_mode == "thinking" and model.calls[-1][2] == "thinking"


def test_qwen3_prompt_style_matches_training_prompt():
    from medipredict.thinking.prompts import SYSTEM_PROMPT

    m = fake_hf(FakeTok())
    m.cfg = {"prompt_style": "qwen3"}
    direct = m.render_prompt("What is anemia?", 64, "direct")
    thinking = m.render_prompt("What is anemia?", 64, "thinking")
    assert SYSTEM_PROMPT in direct and "Answer in under" not in direct
    # Byte-identical messages; only the empty think block differs.
    assert direct == thinking + "<think>\n\n</think>\n\n"
