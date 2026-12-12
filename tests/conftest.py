import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sandwich.features import build_store_week  # noqa: E402


@pytest.fixture(scope="session")
def store_week():
    return build_store_week()
