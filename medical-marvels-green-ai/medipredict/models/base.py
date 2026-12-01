"""4. Single-model inference interface.

Every backend (mock or real) implements this interface, so the pipeline and the
experiment never depend on which model is loaded.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class GenerationOutput:
    text: str
    prompt_tokens: int
    generated_tokens: int
    finish_reason: str  # "stop" (model finished) | "length" (hit max_new_tokens)
    precision: str
    # Qwen3-style hybrid models only (defaults keep other backends unchanged):
    mode: str = ""  # "direct" (enable_thinking=False) | "thinking" (enable_thinking=True) | ""
    thinking_tokens: int = 0  # generated tokens up to and including </think>
    answer_tokens: int = 0  # generated tokens after </think> (or all, if no think block)
    think_content: bool = False  # non-empty reasoning between <think> and </think> was generated


class LocalModel(ABC):
    """A model that runs entirely on the local machine."""

    name: str = "abstract"
    supports_thinking_modes: bool = False  # True: generate() accepts mode="direct"|"thinking"

    @abstractmethod
    def supported_precisions(self) -> tuple[str, ...]:
        """Precisions this backend can actually run on the current hardware."""

    @abstractmethod
    def set_precision(self, precision: str) -> None:
        """Load / switch to the given precision. Must be in supported_precisions()."""

    @abstractmethod
    def generate(self, prompt: str, max_new_tokens: int, reasoning_budget: int) -> GenerationOutput:
        """Generate a response. ``reasoning_budget`` is communicated to the model."""

    @abstractmethod
    def weights_bytes(self) -> int:
        """Bytes occupied by model weights at the current precision."""

    def describe(self) -> dict:
        return {"name": self.name, "supported_precisions": list(self.supported_precisions())}
