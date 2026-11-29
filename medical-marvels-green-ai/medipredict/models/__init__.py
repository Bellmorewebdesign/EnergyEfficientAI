from .base import GenerationOutput, LocalModel


def build_model(model_cfg: dict) -> LocalModel:
    """Factory: ``backend`` = "mock" (default) or "hf" (local open-weight model)."""
    backend = model_cfg.get("backend", "mock")
    if backend == "mock":
        from .mock import MockModel

        return MockModel(model_cfg["mock"])
    if backend == "hf":
        from .hf_local import HFLocalModel

        return HFLocalModel(model_cfg["hf"])
    raise ValueError(f"unknown model backend {backend!r}")


__all__ = ["GenerationOutput", "LocalModel", "build_model"]
