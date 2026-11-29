import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from medipredict.config import load_config  # noqa: E402


@pytest.fixture()
def cfg():
    c = load_config("configs/default.json")
    c["model"]["mock"]["hidden_size"] = 64  # keep tests fast
    c["model"]["mock"]["n_layers"] = 2
    return c


@pytest.fixture()
def pipeline(cfg):
    from medipredict.pipeline import Pipeline

    return Pipeline(cfg)
