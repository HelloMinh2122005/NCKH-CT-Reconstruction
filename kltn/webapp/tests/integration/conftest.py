"""Engine thật cho test tích hợp. DEVICE=cuda|cpu chọn đường chạy."""

import os

import pytest

from tests.conftest import KLTN


@pytest.fixture(scope="session")
def engine():
    from worker.engine import Engine

    eng = Engine(KLTN / "demo/config/models.yaml", os.environ.get("DEVICE", "auto"),
                 int(os.environ.get("TORCH_THREADS", "4")))
    eng.load()
    return eng
