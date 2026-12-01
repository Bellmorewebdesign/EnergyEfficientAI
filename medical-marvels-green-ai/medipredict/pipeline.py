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
    generated_tokens: int = 0
    prompt_tokens: int = 0
    finish_reason: str = ""
    error: str | None = None
    verification: VerificationResult | None = None
    raw_text: str = ""
    mode: str = ""  # "direct" | "thinking" | "" (model without thinking modes)
    thinking_tokens: int = 0
    think_content: bool = False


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
    mode_requested: str = ""  # "auto" | "direct" | "thinking"
    mode: str = ""  # mode actually used for generation (chosen BEFORE encoding)
    mode_reason: str = ""
    router_s: float = 0.0  # time spent choosing the mode (inside the measured block)

    @property
    def final_attempt(self) -> Attempt | None:
        return self.attempts[-1] if self.attempts else None

    @property
    def total_generated_tokens(self) -> int:
        return sum(a.generated_tokens for a in self.attempts)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["risk"]["level"] = self.risk.level.value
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
        tr = cfg.get("thinking_router", {})
        self.thinking_max_new_tokens = int(tr.get("thinking_max_new_tokens", 2048))
        self.router = None
        if getattr(self.model, "supports_thinking_modes", False):
            from .config import resolve_path
            from .thinking.router import RoutingRule

            self.router = RoutingRule.load(resolve_path(tr.get("rule", "configs/router_rule.json")))

    def choose_mode(self, prompt: str, requested: str = "auto") -> tuple[str, str]:
        """Router decision, made before the prompt is encoded. quick -> direct."""
        if self.router is None:
            return "", "model has no thinking modes"
        if requested in ("direct", "thinking"):
            return requested, "forced by caller"
        if requested != "auto":
            raise ValueError(f"mode must be auto, direct or thinking, got {requested!r}")
        mode, reason = self.router.decide({"question": prompt})
        return ("thinking" if mode == "thinking" else "direct"), f"router: {reason}"

    def run(self, prompt: str, budget_mode: str, precision: str, verification_enabled: bool,
            mode: str = "auto") -> QueryResult:
        with local_only(self.cfg.get("local_only", True)):
            complexity = estimate_complexity(prompt, self.cfg["complexity"])
            risk = classify_risk(prompt, self.cfg["risk"])
            decision = self.selector.select(complexity, risk, budget_mode, verification_enabled)
            choice = resolve_precision(precision, self.model.supported_precisions(), self.standard_precision)
            self.model.set_precision(choice.used)  # load before timing: setup cost is not per-query
            result = QueryResult(prompt, complexity, risk, decision, choice)
            result.mode_requested = mode
            _, result.measurement = self.meter.measure(self._execute, result)
        return result

    # ------------------------------------------------------------------
    def _attempt(self, prompt: str, budget: int, precision: str, risk: RiskResult, do_verify: bool,
                 mode: str = "") -> Attempt:
        if mode == "thinking":  # reasoning tokens count against max_new_tokens
            budget = max(budget, self.thinking_max_new_tokens)
        att = Attempt(budget=budget, precision=precision, mode=mode)
        try:
            self.model.set_precision(precision)
            if mode:
                gen = self.model.generate(prompt, max_new_tokens=budget, reasoning_budget=budget, mode=mode)
            else:
                gen = self.model.generate(prompt, max_new_tokens=budget, reasoning_budget=budget)
        except Exception as exc:  # backend failure is handled by the fallback path
            att.error = f"{type(exc).__name__}: {exc}"
            return att
        att.raw_text, att.generated_tokens = gen.text, gen.generated_tokens
        att.thinking_tokens, att.think_content = gen.thinking_tokens, gen.think_content
        att.prompt_tokens, att.finish_reason = gen.prompt_tokens, gen.finish_reason
        if do_verify:
            att.verification = verify(gen, risk, self.cfg["verification"])
        return att

    def _execute(self, r: QueryResult) -> None:
        need_verify = r.budget.require_verification
        import time as _time

        t0 = _time.perf_counter()
        r.mode, r.mode_reason = self.choose_mode(r.prompt, r.mode_requested or "auto")  # before encoding
        r.router_s = _time.perf_counter() - t0
        att = self._attempt(r.prompt, r.budget.max_new_tokens, r.precision.used, r.risk, need_verify, r.mode)
        r.attempts.append(att)

        def ok(a: Attempt) -> bool:
            return a.error is None and (a.verification is None or a.verification.passed)

        retries = int(self.fallback_cfg["max_retries"])
        while not ok(r.attempts[-1]) and len(r.attempts) <= retries:
            prec = r.precision.used
            if self.fallback_cfg["retry_at_standard_precision"]:
                prec = self.standard_precision
            budget = max(self.selector.retry_budget, r.attempts[-1].budget)
            r.attempts.append(self._attempt(r.prompt, budget, prec, r.risk, need_verify, r.mode))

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
