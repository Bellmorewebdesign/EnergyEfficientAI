import socket

import pytest

from medipredict.local_only import NetworkBlockedError, local_only
from medipredict.models.base import GenerationOutput, LocalModel
from medipredict.pipeline import Pipeline


class ScriptedModel(LocalModel):
    """Returns pre-scripted outputs (or raises) per call, to exercise fallback paths."""

    name = "scripted"

    def __init__(self, script, precisions=("fp32", "int8")):
        self.script, self.calls, self._p, self._sup = list(script), [], "fp32", precisions

    def supported_precisions(self):
        return self._sup

    def set_precision(self, p):
        self._p = p

    def weights_bytes(self):
        return 100

    def generate(self, prompt, max_new_tokens, reasoning_budget):
        self.calls.append((max_new_tokens, self._p))
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        text, finish = item
        return GenerationOutput(text, 3, len(text.split()), finish, self._p)


GOOD = ("Reasoning: ok Answer: The pancreas makes insulin.", "stop")
TRUNC = ("Reasoning: still thinking about", "length")


def test_verified_first_time(cfg):
    m = ScriptedModel([GOOD])
    r = Pipeline(cfg, m).run("Which organ produces insulin today?", "adaptive", "fp32", True)
    assert r.outcome == "verified" and len(m.calls) == 1


def test_retry_escalates_budget_and_precision(cfg):
    m = ScriptedModel([TRUNC, GOOD])
    r = Pipeline(cfg, m).run("Which organ produces insulin today?", "adaptive", "int8", True)
    assert r.outcome == "verified_after_retry"
    (b1, p1), (b2, p2) = m.calls
    assert p1 == "int8" and p2 == cfg["precision"]["standard"]
    assert b2 >= cfg["budget"]["retry_budget"] > b1
    assert r.total_generated_tokens == sum(a.generated_tokens for a in r.attempts)


def test_safe_message_after_exhausted_retries(cfg):
    m = ScriptedModel([TRUNC, TRUNC])
    r = Pipeline(cfg, m).run("Which organ produces insulin today?", "adaptive", "fp32", True)
    assert r.outcome == "fallback_safe_message"
    assert cfg["fallback"]["safe_message"] in r.answer
    assert r.model_answer == ""


def test_model_exception_falls_back_even_without_verification(cfg):
    m = ScriptedModel([RuntimeError("boom"), RuntimeError("boom")])
    r = Pipeline(cfg, m).run("Which organ produces insulin today?", "fixed", "fp32", False)
    assert r.outcome == "fallback_safe_message"
    assert r.attempts[0].error.startswith("RuntimeError")


def test_unverified_output_accepted_when_not_required(cfg):
    m = ScriptedModel([TRUNC])
    r = Pipeline(cfg, m).run("Which organ produces insulin today?", "fixed", "fp32", False)
    assert r.outcome == "accepted_unverified" and len(m.calls) == 1


def test_high_risk_forces_verification_and_notice(cfg):
    m = ScriptedModel([TRUNC, GOOD])
    r = Pipeline(cfg, m).run("What are the warning signs of a stroke?", "fixed", "fp32", False)
    assert r.budget.require_verification
    assert r.outcome == "verified_after_retry"
    assert cfg["notices"]["high_risk"] in r.answer


def test_unsupported_precision_is_recorded_not_hidden(cfg):
    m = ScriptedModel([GOOD], precisions=("fp32",))
    r = Pipeline(cfg, m).run("Which organ produces insulin today?", "fixed", "int4", False)
    assert r.precision.requested == "int4" and r.precision.used == "fp32"
    assert not r.precision.supported and "unsupported" in r.precision.note


def test_mock_backend_failure_hook(cfg):
    cfg["model"]["mock"]["fail_on_prompt_substring"] = "FAILME"
    r = Pipeline(cfg).run("FAILME which organ produces insulin?", "adaptive", "fp32", True)
    assert r.outcome == "fallback_safe_message"


def test_disclaimer_always_present(pipeline, cfg):
    r = pipeline.run("Which organ produces insulin?", "adaptive", "fp32", False)
    assert cfg["notices"]["disclaimer"] in r.answer


def test_local_only_blocks_external_connections():
    with local_only(True):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(NetworkBlockedError):
                s.connect(("93.184.216.34", 80))
        finally:
            s.close()


def test_local_only_restores_socket():
    original = socket.socket.connect
    with local_only(True):
        assert socket.socket.connect is not original
    assert socket.socket.connect is original
