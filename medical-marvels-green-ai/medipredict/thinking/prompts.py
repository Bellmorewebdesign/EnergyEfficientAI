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

# ---- live demo chat (v0.4) and the v2 fine-tune -------------------------------------------
# SYSTEM_PROMPT above stays as it was, so the v0.3 benchmarks and the first fine-tune remain
# reproducible. Its three-sentence cap made demo answers too short, so the demo and the v2
# fine-tune use this prompt instead.
SYSTEM_PROMPT_DEMO = (
    "You are MediPredict-AI, an educational assistant for students learning about medicine, part "
    "of a student research prototype. Answer the user's exact question. If it names more than one "
    "condition, drug or idea, cover each one; for a comparison, say what is similar and what is "
    "different. Do not start by repeating the question. Use plain language with correct medical "
    "terms. You do not give personal medical advice; for emergencies, tell people to contact "
    "emergency services."
)
LENGTH_NORMAL = "Answer in one clear paragraph of about 3 to 6 sentences."
LENGTH_DETAIL = ("The user wants a detailed answer: about 150 to 300 words, organised with short "
                 "headings or bullet points where that helps.")


def demo_system(detail: bool = False) -> str:
    return SYSTEM_PROMPT_DEMO + " " + (LENGTH_DETAIL if detail else LENGTH_NORMAL)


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
    """A fresh chat: system + one user turn. No history is ever carried over.

    item["system"], when present (v2/v3 training examples), replaces the v0.3 system prompt.
    item["context"], when present (v3 follow-up examples), is the earlier conversation.
    """
    return ([{"role": "system", "content": item.get("system") or SYSTEM_PROMPT}]
            + list(item.get("context") or [])
            + [{"role": "user", "content": user_message(item)}])
