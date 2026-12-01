"""3. Adaptive reasoning-budget selector.

Fixed mode: always the same token budget (baseline).
Adaptive mode: budget per complexity tier, escalated one tier when the score is
near a boundary, and raised to the conservative budget for high-risk or
uncertain queries.

Safety floor (both modes): high-risk or uncertain queries always require
verification, regardless of whether the condition enables verification.

Reasoning mode (optional ``reasoning`` config): the selector also picks Direct or
Thinking for models that support both (Qwen3). Adaptive mode maps the tier used
(low / medium / high / conservative) to a mode; fixed mode uses ``fixed_mode``.
Thinking gets ``thinking_extra_tokens`` on top of the answer budget, because the
thinking block is generated before the answer. Without a ``reasoning`` section
nothing changes: no mode is requested and budgets are as before.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .complexity import ComplexityResult
from .risk import RiskResult

TIER_ORDER = ["low", "medium", "high"]


@dataclass(frozen=True)
class BudgetDecision:
    max_new_tokens: int  # total generation cap (answer budget + thinking allowance)
    mode: str
    tier_used: str
    conservative: bool
    require_verification: bool
    reasons: list = field(default_factory=list)
    reasoning_mode: str | None = None  # "direct" | "thinking" | None (model default)
    answer_budget: int = 0  # the budget hinted to the model for the answer itself


class BudgetSelector:
    def __init__(self, cfg: dict):
        self.fixed_budget = int(cfg["fixed_budget"])
        self.tier_budgets = {k: int(v) for k, v in cfg["tier_budgets"].items()}
        self.conservative_budget = int(cfg["conservative_budget"])
        self.escalate_near_threshold = bool(cfg.get("escalate_near_threshold", True))
        self.retry_budget = int(cfg.get("retry_budget", self.conservative_budget))
        if not (self.tier_budgets["low"] <= self.tier_budgets["medium"] <= self.tier_budgets["high"]):
            raise ValueError("tier budgets must be non-decreasing low <= medium <= high")
        if self.conservative_budget < self.tier_budgets["high"]:
            raise ValueError("conservative_budget must be >= high tier budget")
        r = cfg.get("reasoning") or {}
        self.reasoning_tiers = dict(r.get("tiers", {}))
        self.fixed_reasoning = r.get("fixed_mode")
        self.thinking_extra = int(r.get("thinking_extra_tokens", 0))
        for m in list(self.reasoning_tiers.values()) + [self.fixed_reasoning]:
            if m not in (None, "direct", "thinking"):
                raise ValueError(f"unknown reasoning mode {m!r}")

    def total_tokens(self, answer_budget: int, reasoning_mode: str | None) -> int:
        return answer_budget + (self.thinking_extra if reasoning_mode == "thinking" else 0)

    def _with_reasoning(self, d: BudgetDecision, override: str | None) -> BudgetDecision:
        if override:
            mode, why = override, "requested"
        elif d.mode == "fixed":
            mode, why = self.fixed_reasoning, "fixed mode setting"
        else:
            mode, why = self.reasoning_tiers.get(d.tier_used), f"tier {d.tier_used}"
        reasons = list(d.reasons)
        if mode:
            reasons.append(f"reasoning {mode} ({why})")
        return BudgetDecision(self.total_tokens(d.max_new_tokens, mode), d.mode, d.tier_used, d.conservative,
                              d.require_verification, reasons, mode, d.max_new_tokens)

    def select(
        self,
        complexity: ComplexityResult,
        risk: RiskResult,
        mode: str,
        verification_enabled: bool,
        reasoning_override: str | None = None,
    ) -> BudgetDecision:
        return self._with_reasoning(self._select(complexity, risk, mode, verification_enabled), reasoning_override)

    def _select(self, complexity, risk, mode, verification_enabled) -> BudgetDecision:
        reasons: list[str] = []
        conservative = risk.conservative
        require_verification = verification_enabled or conservative
        if conservative and not verification_enabled:
            reasons.append("safety floor: verification forced for high-risk/uncertain query")

        if mode == "fixed":
            reasons.append(f"fixed budget {self.fixed_budget}")
            return BudgetDecision(
                self.fixed_budget, mode, "fixed", conservative, require_verification, reasons
            )
        if mode != "adaptive":
            raise ValueError(f"unknown budget mode: {mode!r}")

        tier = complexity.tier
        reasons.append(f"complexity tier {tier} (score {complexity.score:.3f})")
        if complexity.near_threshold and self.escalate_near_threshold and tier != "high":
            tier = TIER_ORDER[TIER_ORDER.index(tier) + 1]
            reasons.append(f"near tier boundary: escalated to {tier}")
        budget = self.tier_budgets[tier]

        if conservative:
            budget = self.conservative_budget
            tier = "conservative"
            reasons.append(
                f"conservative budget {budget}: risk={risk.level.value}, uncertain={risk.uncertain}"
            )
        return BudgetDecision(budget, mode, tier, conservative, require_verification, reasons)
