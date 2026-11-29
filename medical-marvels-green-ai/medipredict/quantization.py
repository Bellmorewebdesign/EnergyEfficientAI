"""5. Optional quantization configuration.

Precisions are named strings. Each backend declares which it supports on the
current hardware; requesting an unsupported one never silently pretends to work:
the pipeline records the fallback explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass

KNOWN_PRECISIONS = ("fp32", "bf16", "fp16", "int8", "int4")
BYTES_PER_PARAM = {"fp32": 4.0, "bf16": 2.0, "fp16": 2.0, "int8": 1.0, "int4": 0.5}


class UnsupportedPrecisionError(RuntimeError):
    pass


@dataclass(frozen=True)
class PrecisionChoice:
    requested: str
    used: str
    supported: bool
    note: str = ""


def resolve_precision(requested: str, supported: tuple[str, ...], fallback: str) -> PrecisionChoice:
    if requested not in KNOWN_PRECISIONS:
        raise ValueError(f"unknown precision {requested!r}; known: {KNOWN_PRECISIONS}")
    if requested in supported:
        return PrecisionChoice(requested, requested, True)
    if fallback not in supported:
        raise UnsupportedPrecisionError(
            f"neither {requested!r} nor fallback {fallback!r} supported (supported={supported})"
        )
    return PrecisionChoice(
        requested, fallback, False, f"{requested} unsupported on this backend/hardware; used {fallback}"
    )
