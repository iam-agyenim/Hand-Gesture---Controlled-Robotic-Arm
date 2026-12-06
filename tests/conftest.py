import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))   # allow running without `pip install -e .`
sys.path.insert(0, str(ROOT / "eval"))  # eval scripts are imported as modules in tests

from gesturearm.config import load_config  # noqa: E402


class FakeClock:
    def __init__(self, t: float = 0.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def clock():
    return FakeClock()
