"""Cheap, explainable quick-vs-thinking router.

The router looks only at the question text (no model call, microseconds of CPU).
A rule is an OR of at most a few threshold conditions on named features:

    think if  reasoning_cues >= 2  OR  numbers >= 2

Every decision returns the condition that fired as its reason.

Fitting (on separate router-development questions, never the hold-out set):
for every candidate rule, route each dev question, look up whether the chosen
mode answered it correctly and how much energy it used, and pick the
lowest-energy rule whose accuracy is within `tolerance` of always-thinking.
Ties: fewer conditions, then higher accuracy. Leave-one-out cross-validation of
the whole fitting procedure estimates how well that generalizes.
"""

from __future__ import annotations

import itertools
import json
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

CALC = re.compile(r"\b(calculate|compute|how many|how much|dose|dosage|mg/kg|per kg|rate|ratio|percent|%|ml/|mmol|units?)\b", re.I)
MULTI = re.compile(r"\b(and|then|compare|versus|vs|difference|explain why|mechanism|which of the following)\b", re.I)
NEG = re.compile(r"\b(except|not|least|false|incorrect)\b", re.I)
CUES = re.compile(r"\b(why|how does|how do|explain|mechanism|compare|differentiate|distinguish|predict|"
                  r"most likely|best next|next step|interpret|calculate|derive)\b", re.I)
NUM = re.compile(r"\b\d+(?:\.\d+)?\b")

FEATURES = ("n_words", "numbers", "calc_terms", "reasoning_cues", "multi_part", "negation", "is_mcq", "n_options")


def features(item: dict) -> dict:
    q = item["question"]
    choices = item.get("choices") or []
    return {
        "n_words": len(q.split()),
        "numbers": len(NUM.findall(q)),
        "calc_terms": len(CALC.findall(q)),
        "reasoning_cues": len(CUES.findall(q)),
        "multi_part": len(MULTI.findall(q)) + max(q.count("?") - 1, 0),
        "negation": len(NEG.findall(q)) if choices else 0,
        "is_mcq": int(bool(choices)),
        "n_options": len(choices),
    }


@dataclass(frozen=True)
class Condition:
    feature: str
    threshold: float

    def holds(self, f: dict) -> bool:
        return f[self.feature] >= self.threshold

    def text(self) -> str:
        return f"{self.feature} >= {self.threshold:g}"


class RoutingRule:
    def __init__(self, conditions: list[Condition], meta: dict | None = None):
        self.conditions = list(conditions)
        self.meta = meta or {}

    def decide(self, item: dict) -> tuple[str, str]:
        f = features(item)
        for c in self.conditions:
            if c.holds(f):
                return "thinking", f"{c.text()} (value {f[c.feature]:g})"
        if not self.conditions:
            return "quick", "empty rule: always quick"
        return "quick", "no condition met: " + "; ".join(f"{c.feature}={f[c.feature]:g}" for c in self.conditions)

    def describe(self) -> str:
        return "think if " + " OR ".join(c.text() for c in self.conditions) if self.conditions else "always quick"

    def to_json(self) -> dict:
        return {"conditions": [{"feature": c.feature, "threshold": c.threshold} for c in self.conditions],
                "rule": self.describe(), **self.meta}

    @classmethod
    def load(cls, path: str | Path) -> "RoutingRule":
        d = json.loads(Path(path).read_text())
        return cls([Condition(c["feature"], float(c["threshold"])) for c in d["conditions"]],
                   {k: v for k, v in d.items() if k not in ("conditions", "rule")})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=2))


# --------------------------------------------------------------------------- fitting
@dataclass
class DevOutcome:
    """Per-question results of running BOTH modes on a dev question (averaged over repeats)."""
    item: dict
    acc_quick: float
    acc_think: float
    wh_quick: float
    wh_think: float
    s_quick: float
    s_think: float


def aggregate_dev(rows: list[dict], items: dict) -> list[DevOutcome]:
    """rows: benchmark rows with condition in {quick, thinking}, graded (score not None)."""
    by: dict = {}
    for r in rows:
        if r["condition"] not in ("quick", "thinking") or r.get("score") in (None, ""):
            continue
        if r.get("energy_wh") in (None, ""):
            continue
        by.setdefault(r["question_id"], {}).setdefault(r["condition"], []).append(r)
    out = []
    for qid, modes in by.items():
        if set(modes) != {"quick", "thinking"}:
            continue

        def m(rs, k):
            return statistics.fmean(float(x[k]) for x in rs)

        out.append(DevOutcome(items[qid], m(modes["quick"], "score"), m(modes["thinking"], "score"),
                              m(modes["quick"], "energy_wh"), m(modes["thinking"], "energy_wh"),
                              m(modes["quick"], "total_s"), m(modes["thinking"], "total_s")))
    return out


def evaluate(rule: RoutingRule, dev: list[DevOutcome], feats: list[dict] | None = None) -> dict:
    feats = feats if feats is not None else [features(d.item) for d in dev]
    acc = wh = secs = 0.0
    n_think = 0
    for d, f in zip(dev, feats):
        think = any(c.holds(f) for c in rule.conditions)
        n_think += think
        acc += d.acc_think if think else d.acc_quick
        wh += d.wh_think if think else d.wh_quick
        secs += d.s_think if think else d.s_quick
    n = len(dev) or 1
    return {"accuracy": acc / n, "wh_per_answer": wh / n, "s_per_answer": secs / n, "share_thinking": n_think / n}


def baselines(dev: list[DevOutcome]) -> dict:
    n = len(dev) or 1
    oracle_acc = oracle_wh = 0.0
    for d in dev:  # cheapest mode among those with the best accuracy for this question
        if d.acc_think > d.acc_quick or (d.acc_think == d.acc_quick and d.wh_think < d.wh_quick):
            oracle_acc, oracle_wh = oracle_acc + d.acc_think, oracle_wh + d.wh_think
        else:
            oracle_acc, oracle_wh = oracle_acc + d.acc_quick, oracle_wh + d.wh_quick
    return {
        "always_quick": {"accuracy": sum(d.acc_quick for d in dev) / n, "wh_per_answer": sum(d.wh_quick for d in dev) / n,
                         "s_per_answer": sum(d.s_quick for d in dev) / n, "share_thinking": 0.0},
        "always_thinking": {"accuracy": sum(d.acc_think for d in dev) / n, "wh_per_answer": sum(d.wh_think for d in dev) / n,
                            "s_per_answer": sum(d.s_think for d in dev) / n, "share_thinking": 1.0},
        "oracle_per_question": {"accuracy": oracle_acc / n, "wh_per_answer": oracle_wh / n,
                                "note": "upper bound; needs hindsight, not a real router"},
    }


def candidate_rules(dev: list[DevOutcome], max_conditions: int = 2, feats: list[dict] | None = None,
                    max_thresholds: int = 8) -> list[RoutingRule]:
    feats = feats if feats is not None else [features(d.item) for d in dev]
    conds = []
    for name in FEATURES:
        vals = sorted({f[name] for f in feats if f[name] > 0})
        if len(vals) > max_thresholds:  # keep evenly spaced quantiles
            vals = sorted({vals[round(i * (len(vals) - 1) / (max_thresholds - 1))] for i in range(max_thresholds)})
        conds += [Condition(name, float(v)) for v in vals]
    rules = [RoutingRule([])]
    for k in range(1, max_conditions + 1):
        for combo in itertools.combinations(conds, k):
            if len({c.feature for c in combo}) == k:
                rules.append(RoutingRule(list(combo)))
    return rules


def fit_rule(dev: list[DevOutcome], tolerance: float = 0.0, max_conditions: int = 2) -> tuple[RoutingRule, dict]:
    """Lowest-energy rule with accuracy >= always-thinking accuracy - tolerance."""
    target = baselines(dev)["always_thinking"]["accuracy"] - tolerance
    feats = [features(d.item) for d in dev]
    best, best_key, best_eval = None, None, None
    for rule in candidate_rules(dev, max_conditions, feats):
        ev = evaluate(rule, dev, feats)
        if ev["accuracy"] + 1e-9 < target:
            continue
        key = (round(ev["wh_per_answer"], 9), len(rule.conditions), -ev["accuracy"])
        if best_key is None or key < best_key:
            best, best_key, best_eval = rule, key, ev
    if best is None:  # nothing reaches the target: fall back to always thinking
        best = RoutingRule([Condition("n_words", 0.0)], {"note": "no rule met the accuracy target; always thinking"})
        best_eval = evaluate(best, dev, feats)
    return best, best_eval


def loocv(dev: list[DevOutcome], tolerance: float = 0.0, max_conditions: int = 2) -> dict:
    """Leave-one-out estimate of the fitting procedure's out-of-sample accuracy/energy/time."""
    acc = wh = secs = 0.0
    think = 0
    for i, held in enumerate(dev):
        rule, _ = fit_rule(dev[:i] + dev[i + 1:], tolerance, max_conditions)
        t = any(c.holds(features(held.item)) for c in rule.conditions)
        think += t
        acc += held.acc_think if t else held.acc_quick
        wh += held.wh_think if t else held.wh_quick
        secs += held.s_think if t else held.s_quick
    n = len(dev) or 1
    return {"accuracy": acc / n, "wh_per_answer": wh / n, "s_per_answer": secs / n, "share_thinking": think / n,
            "folds": len(dev)}
