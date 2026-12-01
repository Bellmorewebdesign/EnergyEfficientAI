"""Deterministic mock model for testing pipeline logic.

What is REAL here:
  * per-token compute: each emitted token runs a small stack of matrix
    multiplies in the selected dtype (float32 / float16 / int8), so latency and
    CPU time respond to token count and numeric precision on real hardware.

What is SIMULATED (and labeled as such in every result):
  * the answer text, which comes from a canned knowledge file;
  * "overthinking": reasoning length grows with the budget it is given;
  * accuracy loss when the budget is smaller than an item's needed reasoning;
  * quantization accuracy effects (configured per precision in mock_effects).

Mock quality numbers therefore validate the pipeline, NOT any model.
"""

from __future__ import annotations

import hashlib
import math
import re

import numpy as np

from ..config import load_json
from ..quantization import BYTES_PER_PARAM
from .base import GenerationOutput, LocalModel

_DTYPES = {"fp32": np.float32, "fp16": np.float16, "int8": np.int8, "int4": np.int8}


class MockModel(LocalModel):
    name = "mock-deterministic"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.knowledge = load_json(cfg["knowledge_file"])
        self.hidden = int(cfg["hidden_size"])
        self.layers = int(cfg["n_layers"])
        self.words_per_step = int(cfg["words_per_reasoning_step"])
        self.overthink_fraction = float(cfg["overthink_fraction"])
        self.effects = cfg["mock_effects"]
        self.fail_on_prompt_substring = cfg.get("fail_on_prompt_substring")  # test hook
        self._precision = None
        self._weights: list[np.ndarray] = []
        self._cache: dict[str, list[np.ndarray]] = {}
        self.set_precision("fp32")

    # --- interface ------------------------------------------------------
    def supported_precisions(self) -> tuple[str, ...]:
        return tuple(self.cfg.get("precisions", ["fp32", "fp16", "int8", "int4"]))

    def set_precision(self, precision: str) -> None:
        if precision not in self.supported_precisions():
            raise ValueError(f"mock does not support {precision}")
        if precision == self._precision:
            return
        if precision in self._cache:
            self._weights, self._precision = self._cache[precision], precision
            return
        rng = np.random.default_rng(int(self.cfg.get("seed", 0)))
        dtype = _DTYPES[precision]
        if np.issubdtype(dtype, np.integer):
            mats = [rng.integers(-8, 8, (self.hidden, self.hidden), dtype=np.int8) for _ in range(self.layers)]
        else:
            mats = [
                (rng.standard_normal((self.hidden, self.hidden)) / math.sqrt(self.hidden)).astype(dtype)
                for _ in range(self.layers)
            ]
        self._weights = self._cache[precision] = mats
        self._precision = precision

    def weights_bytes(self) -> int:
        # int4 is stored packed (2 params/byte) in a real deployment; the mock
        # computes it with an int8 kernel but reports the packed footprint.
        return int(self.hidden * self.hidden * self.layers * BYTES_PER_PARAM[self._precision])

    def generate(self, prompt: str, max_new_tokens: int, reasoning_budget: int,
                 reasoning_mode: str | None = None) -> GenerationOutput:
        if self.fail_on_prompt_substring and self.fail_on_prompt_substring in prompt:
            raise RuntimeError("mock model simulated backend failure")
        entry = self._lookup(prompt)
        effect = self.effects.get(self._precision, {})

        facts = list(entry["facts"])
        answer_words = len(" ".join(facts).split()) + 1
        needed = int(round(entry["reasoning_steps"] * self.words_per_step * (1 + effect.get("extra_reasoning_frac", 0.0))))
        available = max(reasoning_budget - answer_words, 0)
        # Simulated overthinking: the model fills a fraction of whatever budget it gets.
        reasoning_len = max(min(needed, available), int(self.overthink_fraction * available))

        # Simulated accuracy loss from too little reasoning.
        if needed > 0 and available < needed:
            shortfall = 1 - available / needed
            facts = facts[: max(len(facts) - math.ceil(shortfall * len(facts)), 0)]
        # Simulated quantization accuracy loss (deterministic per item).
        drop = int(effect.get("drop_facts", 0))
        if drop and self._stable_hash(entry["id"]) % 2 == 0:
            facts = facts[: max(len(facts) - drop, 0)]

        tokens = ["Reasoning:"] + self._reasoning_words(entry, reasoning_len)
        tokens += ["Answer:"] + (" ".join(facts).split() if facts else ["I", "cannot", "answer", "reliably."])

        emitted = tokens[:max_new_tokens]
        x = self._initial_state(prompt)
        for _ in emitted:  # REAL compute per emitted token
            x = self._forward(x)
        finish = "stop" if len(emitted) == len(tokens) else "length"
        return GenerationOutput(
            text=" ".join(emitted),
            prompt_tokens=len(prompt.split()),
            generated_tokens=len(emitted),
            finish_reason=finish,
            precision=self._precision,
        )

    # --- internals --------------------------------------------------------
    @staticmethod
    def _stable_hash(s: str) -> int:
        return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)

    def _lookup(self, prompt: str) -> dict:
        lower = prompt.lower()
        best, best_hits = None, 0
        for entry in self.knowledge["entries"]:
            hits = sum(1 for t in entry["triggers"] if re.search(r"\b" + re.escape(t), lower))
            if hits > best_hits:
                best, best_hits = entry, hits
        return best or self.knowledge["default_entry"]

    def _reasoning_words(self, entry: dict, n: int) -> list[str]:
        vocab = entry.get("reasoning_vocab") or ["consider", "the", "relevant", "factors", "carefully"]
        return [vocab[i % len(vocab)] for i in range(n)]

    def _initial_state(self, prompt: str) -> np.ndarray:
        rng = np.random.default_rng(self._stable_hash(prompt))
        if self._precision in ("int8", "int4"):
            return rng.integers(-8, 8, (1, self.hidden), dtype=np.int8)
        return rng.standard_normal((1, self.hidden)).astype(_DTYPES[self._precision])

    def _forward(self, x: np.ndarray) -> np.ndarray:
        if self._precision in ("int8", "int4"):
            for w in self._weights:
                acc = np.matmul(x, w, dtype=np.int32)  # int32 accumulate, like real int8 kernels
                x = np.clip(acc >> 6, -127, 127).astype(np.int8)  # requantize
            return x
        for w in self._weights:
            x = np.tanh(x @ w)
        return x
