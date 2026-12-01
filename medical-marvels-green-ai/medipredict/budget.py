"""3. Adaptive reasoning-budget selector.

Fixed mode: always the same token budget (baseline).
Adaptive mode: budget per complexity tier, escalated one tier when the score is
near a boundary, and raised to the conservative budget for high-risk or
uncertain queries.

Safety floor (both modes): high-risk or uncertain queries always require
verification, regardless of whether the condition enables verification.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .complexity import ComplexityResult
from .risk import RiskResult

TIER_ORDER = ["low", "medium", "high"]


@dataclass(frozen=True)
class BudgetDecision:
    max_new_tokens: int
    mode: str
    tier_used: str
    conservative: bool
    require_verification: bool
    reasons: list = field(default_factory=list)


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

    def select(
        self,
        complexity: ComplexityResult,
        risk: RiskResult,
        mode: str,
        verification_enabled: bool,
    ) -> BudgetDecision:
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
