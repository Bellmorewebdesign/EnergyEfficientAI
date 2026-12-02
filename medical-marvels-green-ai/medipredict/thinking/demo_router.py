"""Router for the live demo chat (v0.4).

The v0.3 benchmark rule (configs/router_rule.json: think if reasoning_cues >= 2 OR numbers >= 2)
was hand-set for exam-style questions. In conversation it sent "Compare the warning signs of a
stroke and a heart attack." to Direct, because "compare" is only one cue. This router is for
chat questions and is still cheap and explainable: plain text rules, no model call.

Thinking when the latest question:
  * asks why, or how something works or happens
  * asks to explain, interpret, diagnose or work something out
  * asks for a detailed or long answer
  * has two or more numbers to work with
  * is long (25+ words)
Otherwise Direct (definitions, single facts, short lists, and since v0.5 plain comparisons: on the
2 Dec baseline, base Direct scored 94.8 on comparisons vs 99.2 for Thinking at about a third of the energy,
while it lagged most on why/how, "in detail" and follow-up questions, which still go to Thinking).

A short follow-up that only asks for more ("make it longer", "detail your response", "tell me
more") is answered as a detailed re-ask of the previous question, so the model expands instead of
repeating its last answer.

The benchmark router (router.py) is unchanged, so earlier measured results stay reproducible.
"""

from __future__ import annotations

import re

COMPARE = re.compile(
    r"\b(compare[ds]?|comparing|comparison|contrast|versus|vs\.?|differ(?:s|ence|ences|ent)?|"
    r"distinguish|differentiate|similarit(?:y|ies)|pros and cons|advantages and disadvantages|"
    r"better than|worse than|which is (?:better|worse|more|less))\b", re.I)
WHY_HOW = re.compile(
    r"\b(why|how (?:does|do|did|can|could|would|might|exactly)|what happens|what would happen|"
    r"mechanism|pathophysiology|cause[sd]? by|leads? to|relationship between|effect of|affects?|"
    r"interact(?:s|ion)?)\b", re.I)
REASON = re.compile(
    r"\b(explain|explanation|interpret|diagnos(?:e|is)|most likely|next step|should (?:i|you|a|the|they|we)|"
    r"calculate|compute|work out|estimate|step[- ]by[- ]step|reason(?:ing)?|evaluate|analy[sz]e)\b", re.I)
DETAIL = re.compile(
    r"\b(detail(?:s|ed)?|in[- ]depth|elaborate|thorough(?:ly)?|comprehensive|lengthy|"
    r"long(?:er)? (?:answer|response|reply|explanation|version)|make (?:it|that|this|your \w+) long(?:er)?|"
    r"expand(?: on)?|everything about|full explanation|more about|more info(?:rmation)?|tell me more|go deeper)\b",
    re.I)
NUM = re.compile(r"\b\d+(?:\.\d+)?\b")

# A follow-up that only asks for more, with no new topic of its own.
MORE_ONLY = re.compile(
    r"^\s*(?:please\s+|can you\s+|could you\s+|now\s+)*"
    r"(?:make (?:it|that|your (?:answer|response|reply))\s+(?:longer|more detailed|detailed|long|in[- ]depth)|"
    r"(?:give|write) (?:me )?(?:a )?(?:longer|more detailed|detailed|long) (?:answer|response|version|reply)|"
    r"(?:add |give )?more details?|(?:go into )?more detail|tell me more|explain (?:more|further|that|it)(?: in detail)?|"
    r"elaborate(?: (?:on that|on it|more))?|expand(?: on (?:that|it))?|go on|keep going|continue|"
    r"detail your (?:answer|response|reply)|be more detailed|longer(?: please)?|more)"
    r"(?:\s+please)?[\s.!?]*$", re.I)

REASONS = {
    "compare": "Direct: a straightforward comparison, which Direct mode answers well.",
    "why_how": "Thinking: the question asks why or how something works.",
    "reason": "Thinking: the question asks the model to explain or work something out.",
    "detail": "Thinking: you asked for a detailed answer.",
    "numbers": "Thinking: the question includes numbers to work with.",
    "long": "Thinking: a long question with several parts.",
    "more": "Thinking: you asked for more detail, so the previous question is answered in depth.",
    "direct": "Direct: a single fact or definition, answered straight away.",
}


def classify(question: str) -> tuple[str, str, bool]:
    """(mode, reason key, wants_detail) for one question's text."""
    q = question.strip()
    detail = bool(DETAIL.search(q))
    if WHY_HOW.search(q):
        return "thinking", "why_how", detail
    if REASON.search(q):
        return "thinking", "reason", detail
    if detail:
        return "thinking", "detail", True
    if COMPARE.search(q) and len(q.split()) < 25:
        # v0.5: plain comparisons go to Direct (checked before the numbers rule, so "type 1 and type 2"
        # isn't mistaken for a calculation). Baseline (2 Dec): base Direct 94.8 vs Thinking 99.2 on
        # comparisons, at about a third of the energy. Thinking is kept for why/how, detail and the like.
        return "direct", "compare", False
    if len(NUM.findall(q)) >= 2:
        return "thinking", "numbers", detail
    if len(q.split()) >= 25:
        return "thinking", "long", detail
    return "direct", "direct", False


# Which kinds of question get Thinking mode. The question classifier is the same for every policy;
# only this choice differs, so policies can be measured side by side (scripts/eval_demo.py, mode
# "routed@<policy>") and switched in the bridge (--policy).
#   v0.5           base qwen3:8b (2 Dec): Thinking for why/how, explain, detail, numbers, long, "more"
#   direct-detail  fine-tuned v3 (3 Dec): Direct matched or beat Thinking everywhere except "in detail",
#                  so Thinking only for detail requests, "make it longer" and calculations
#   direct-first   Thinking only for calculations; detail requests still get the longer-answer prompt
POLICIES = {
    "v0.5": {"why_how", "reason", "detail", "numbers", "long", "more"},
    "direct-detail": {"detail", "more", "numbers"},
    "direct-first": {"numbers"},
}
DEFAULT_POLICY = "v0.5"

DIRECT_REASONS = {
    "why_how": "Direct: our fine-tuned model explains how and why without extra reasoning.",
    "reason": "Direct: our fine-tuned model explains this well without extra reasoning.",
    "detail": "Direct: a detailed answer, written straight away.",
    "more": "Direct: a more detailed answer to your previous question, written straight away.",
    "long": "Direct: answered straight away.",
}


def route_chat(messages: list[dict], policy: str = DEFAULT_POLICY) -> dict:
    """Decide the mode for the latest user turn under a routing policy (see POLICIES).

    Returns {"mode", "reason", "detail", "messages"}; "messages" is what the model should see
    (the same list, or with a bare "make it longer" follow-up rewritten as a detailed re-ask).
    """
    r = _route(messages)
    think_for = POLICIES.get(policy, POLICIES[DEFAULT_POLICY])
    if r["mode"] == "thinking" and r["detail"] and "detail" in think_for:
        r["key"] = "detail"          # "Explain in detail ..." counts as a detail request in any policy
    if r["mode"] == "thinking" and r["key"] not in think_for:
        r.update(mode="direct", reason=DIRECT_REASONS.get(r["key"], REASONS["direct"]))
    r.pop("key")
    return r


def _route(messages: list[dict]) -> dict:
    last = messages[-1]["content"]
    if MORE_ONLY.match(last):
        prev = next((m["content"] for m in reversed(messages[:-1]) if m["role"] == "user"
                     and not MORE_ONLY.match(m["content"])), None)
        if prev:
            rewritten = messages[:-1] + [{"role": "user", "content":
                                          f"Give a detailed, complete answer to my earlier question, going "
                                          f"beyond your previous reply: {prev}"}]
            return {"mode": "thinking", "reason": REASONS["more"], "detail": True, "messages": rewritten, "key": "more"}
    mode, key, detail = classify(last)
    return {"mode": mode, "reason": REASONS[key], "detail": detail, "messages": messages, "key": key}


QUESTION_START = re.compile(r"^(what|how|why|who|when|where|which|is|are|can|could|do|does|should|will)\b", re.I)
LABEL_START = re.compile(r"^(summary|answer|key points?)\s*:\s*", re.I)


class LeadQuestionStripper:
    """Drops an opening question the model writes before its answer.

    The first fine-tune learned MedQuAD's habit of starting with a heading-like question
    ("What are the signs and symptoms of hypertension? Many people ..."). Streaming-safe: the
    start of the answer is held back until the first sentence ends and some text follows it (or
    240 characters), then released with the question removed. If nothing follows the question,
    it is kept, so an answer is never emptied. After that, text passes straight through.
    """

    HOLD = 240

    def __init__(self):
        self.buf = ""
        self.done = False

    def feed(self, text: str) -> str:
        if self.done:
            return text
        self.buf += text
        lead = LABEL_START.sub("", self.buf.lstrip())
        if len(lead) < self.HOLD:
            m = re.search(r"[?.!\n]", lead)
            if not m:
                return ""
            if lead[m.start()] == "?" and not lead[m.end():].strip():
                return ""      # wait for text after the question before deciding
        return self._release()

    def flush(self) -> str:
        return "" if self.done else self._release()

    def _release(self) -> str:
        self.done = True
        s = LABEL_START.sub("", self.buf.lstrip())
        self.buf = ""
        m = re.search(r"[?.!\n]", s)
        if m and s[m.start()] == "?" and QUESTION_START.match(s) and m.start() < self.HOLD:
            rest = s[m.end():].lstrip()
            if rest:
                return rest
        return s
