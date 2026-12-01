"""End-to-end inference pipeline.

query -> complexity estimate -> risk classification -> budget selection
      -> precision resolution -> generation -> verification -> retry/fallback
All model work for a query (including retries) happens inside one measured block.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .budget import BudgetDecision, BudgetSelector
from .complexity import ComplexityResult, estimate_complexity
from .local_only import local_only
from .measurement import Measurement, Meter
from .models import LocalModel, build_model
from .quantization import PrecisionChoice, resolve_precision
from .risk import RiskResult, classify_risk
from .verification import VerificationResult, extract_answer, verify


@dataclass
class Attempt:
    budget: int
    precision: str
    reasoning_mode: str = "default"  # what actually ran (reported by the model)
    thinking_tokens: int = 0
    answer_tokens: int = 0
    thinking_text: str = ""
    generated_tokens: int = 0
    prompt_tokens: int = 0
    finish_reason: str = ""
    error: str | None = None
    verification: VerificationResult | None = None
    raw_text: str = ""


@dataclass
class QueryResult:
    prompt: str
    complexity: ComplexityResult
    risk: RiskResult
    budget: BudgetDecision
    precision: PrecisionChoice
    attempts: list = field(default_factory=list)
    outcome: str = ""  # see OUTCOMES
    answer: str = ""  # final answer text shown to the user (with notices)
    model_answer: str = ""  # answer portion produced by the model (no notices)
    measurement: Measurement | None = None

    @property
    def reasoning_mode(self) -> str:
        """The reasoning mode that produced the final answer."""
        a = self.final_attempt
        return a.reasoning_mode if a else "default"

    @property
    def final_attempt(self) -> Attempt | None:
        return self.attempts[-1] if self.attempts else None

    @property
    def total_generated_tokens(self) -> int:
        return sum(a.generated_tokens for a in self.attempts)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["risk"]["level"] = self.risk.level.value
        d["reasoning_mode"] = self.reasoning_mode
        d["thinking_tokens"] = sum(a.thinking_tokens for a in self.attempts)
        d["answer_tokens"] = sum(a.answer_tokens for a in self.attempts)
        return d


OUTCOMES = (
    "accepted_unverified",  # verification not required; output returned as is
    "verified",  # passed verification first time
    "verified_after_retry",  # failed, retried, passed
    "fallback_safe_message",  # failed (or errored) after retries: safe message returned
)


class Pipeline:
    def __init__(self, cfg: dict, model: LocalModel | None = None):
        self.cfg = cfg
        self.model = model or build_model(cfg["model"])
        self.selector = BudgetSelector(cfg["budget"])
        self.meter = Meter(cfg["measurement"])
        self.fallback_cfg = cfg["fallback"]
        self.standard_precision = cfg["precision"]["standard"]

    def run(self, prompt: str, budget_mode: str, precision: str, verification_enabled: bool,
            reasoning_mode: str | None = None) -> QueryResult:
        with local_only(self.cfg.get("local_only", True)):
            complexity = estimate_complexity(prompt, self.cfg["complexity"])
            risk = classify_risk(prompt, self.cfg["risk"])
            decision = self.selector.select(complexity, risk, budget_mode, verification_enabled, reasoning_mode)
            choice = resolve_precision(precision, self.model.supported_precisions(), self.standard_precision)
            self.model.set_precision(choice.used)  # load before timing: setup cost is not per-query
            result = QueryResult(prompt, complexity, risk, decision, choice)
            _, result.measurement = self.meter.measure(self._execute, result)
        return result

    # ------------------------------------------------------------------
    def _attempt(self, prompt: str, budget: int, precision: str, risk: RiskResult, do_verify: bool,
                 reasoning_mode: str | None = None) -> Attempt:
        total = self.selector.total_tokens(budget, reasoning_mode)
        att = Attempt(budget=total, precision=precision)
        try:
            self.model.set_precision(precision)
            extra = {"reasoning_mode": reasoning_mode} if reasoning_mode else {}  # older models lack the kwarg
            gen = self.model.generate(prompt, max_new_tokens=total, reasoning_budget=budget, **extra)
        except Exception as exc:  # backend failure is handled by the fallback path
            att.error = f"{type(exc).__name__}: {exc}"
            return att
        att.reasoning_mode = gen.reasoning_mode
        att.thinking_tokens, att.answer_tokens, att.thinking_text = gen.thinking_tokens, gen.answer_tokens, gen.thinking_text
        att.raw_text, att.generated_tokens = gen.text, gen.generated_tokens
        att.prompt_tokens, att.finish_reason = gen.prompt_tokens, gen.finish_reason
        if do_verify:
            att.verification = verify(gen, risk, self.cfg["verification"])
        return att

    def _execute(self, r: QueryResult) -> None:
        need_verify = r.budget.require_verification
        mode = r.budget.reasoning_mode
        answer_budget = r.budget.answer_budget or r.budget.max_new_tokens
        att = self._attempt(r.prompt, answer_budget, r.precision.used, r.risk, need_verify, mode)
        r.attempts.append(att)

        def ok(a: Attempt) -> bool:
            return a.error is None and (a.verification is None or a.verification.passed)

        retries = int(self.fallback_cfg["max_retries"])
        while not ok(r.attempts[-1]) and len(r.attempts) <= retries:
            prec = r.precision.used
            if self.fallback_cfg["retry_at_standard_precision"]:
                prec = self.standard_precision
            budget = max(self.selector.retry_budget, answer_budget)
            r.attempts.append(self._attempt(r.prompt, budget, prec, r.risk, need_verify, mode))

        last = r.attempts[-1]
        if ok(last):
            r.model_answer = extract_answer(last.raw_text)
            if not need_verify:
                r.outcome = "accepted_unverified"
            else:
                r.outcome = "verified" if len(r.attempts) == 1 else "verified_after_retry"
            body = r.model_answer
        else:
            r.outcome = "fallback_safe_message"
            body = self.fallback_cfg["safe_message"]

        notices = []
        if r.risk.conservative:
            notices.append(self.cfg["notices"]["high_risk"])
        notices.append(self.cfg["notices"]["disclaimer"])
        r.answer = body + "\n\n" + "\n".join(notices)
