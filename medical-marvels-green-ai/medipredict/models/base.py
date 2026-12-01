"""4. Single-model inference interface.

Every backend (mock or real) implements this interface, so the pipeline and the
experiment never depend on which model is loaded.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

REASONING_MODES = ("direct", "thinking")


@dataclass
class GenerationOutput:
    text: str
    prompt_tokens: int
    generated_tokens: int
    finish_reason: str  # "stop" (model finished) | "length" (hit max_new_tokens)
    precision: str
    # Which reasoning mode actually ran: "direct" | "thinking" | "default" (model has no switch).
    reasoning_mode: str = "default"
    thinking_tokens: int = 0  # tokens spent inside <think>...</think>
    answer_tokens: int = 0  # tokens after the thinking block (the visible answer)
    thinking_text: str = ""  # kept for inspection; never shown to visitors or verified


class LocalModel(ABC):
    """A model that runs entirely on the local machine."""

    name: str = "abstract"

    @abstractmethod
    def supported_precisions(self) -> tuple[str, ...]:
        """Precisions this backend can actually run on the current hardware."""

    @abstractmethod
    def set_precision(self, precision: str) -> None:
        """Load / switch to the given precision. Must be in supported_precisions()."""

    @abstractmethod
    def generate(self, prompt: str, max_new_tokens: int, reasoning_budget: int,
                 reasoning_mode: str | None = None) -> GenerationOutput:
        """Generate a response. ``reasoning_budget`` is communicated to the model.

        ``reasoning_mode`` is "direct" (no thinking block) or "thinking". Models
        without a switch ignore it and report ``reasoning_mode="default"``.
        """

    def supports_reasoning_modes(self) -> bool:
        return False

    @abstractmethod
    def weights_bytes(self) -> int:
        """Bytes occupied by model weights at the current precision."""

    def describe(self) -> dict:
        return {"name": self.name, "supported_precisions": list(self.supported_precisions())}
