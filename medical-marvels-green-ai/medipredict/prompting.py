"""Prompt construction shared by fine-tuning and inference.

Training and inference MUST build prompts identically, otherwise the fine-tuned
model sees a different input distribution at deployment. Both import from here.

The budget hint tells the model roughly how long its answer may be. During
fine-tuning each target answer is trimmed to fit the hinted budget, so the
model learns to respect it — this is what lets the adaptive budget selector
actually change how many tokens a real model generates.
"""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You are MediPredict-AI, an educational health-information assistant in a research "
    "prototype. You do not diagnose, prescribe or give individual dosing. Reply in the form "
    "'Answer: <concise answer>'. For anything potentially urgent, advise contacting a "
    "qualified clinician or emergency services."
)

WORDS_PER_TOKEN = 0.6  # conservative words-per-token ratio for English with BPE tokenizers


def budget_words(budget_tokens: int) -> int:
    return max(int(budget_tokens * WORDS_PER_TOKEN), 16)


def budget_hint(budget_tokens: int) -> str:
    return f"(Answer in under about {budget_words(budget_tokens)} words.)"


def build_messages(question: str, budget_tokens: int) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{question.strip()}\n\n{budget_hint(budget_tokens)}"},
    ]


def plain_prompt(question: str, budget_tokens: int) -> str:
    """Fallback when a tokenizer has no chat template."""
    m = build_messages(question, budget_tokens)
    return f"{m[0]['content']}\n\nQuestion: {m[1]['content']}\n"


def format_target(answer: str) -> str:
    return f"Answer: {answer.strip()}"
