"""The single system instruction and user template shared by evaluation and training.

Both Qwen3 modes get byte-identical messages; only Ollama's `think` field differs.
The fine-tuner imports the same strings, so the tuned model is trained on exactly
the prompt it is evaluated with. No "/think" or "/no_think" soft switches are
used: mode is controlled only by the explicit `think` field (or, in training,
by the chat template's enable_thinking flag).
"""

from __future__ import annotations

SYSTEM_PROMPT = (
    "You are MediPredict-AI, an educational assistant for medical students in a research "
    "prototype. Answer the question accurately. Keep your visible answer to at most three "
    "sentences. You do not give personal medical advice; for emergencies, tell people to "
    "contact emergency services."
)

MCQ_INSTRUCTION = "Start your answer with the letter of the correct option, then explain briefly."


def user_message(item: dict) -> str:
    """Question text, plus lettered options for multiple-choice items."""
    q = item["question"].strip()
    choices = item.get("choices")
    if not choices:
        return q
    letters = "ABCDEFGH"
    opts = "\n".join(f"{letters[i]}. {c}" for i, c in enumerate(choices))
    return f"{q}\n\nOptions:\n{opts}\n\n{MCQ_INSTRUCTION}"


def messages_for(item: dict) -> list[dict]:
    """A fresh chat: system + one user turn. No history is ever carried over."""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message(item)}]
