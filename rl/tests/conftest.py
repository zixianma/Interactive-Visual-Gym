from pathlib import Path

import pytest

from interact_env.registry import ADAPTERS


@pytest.fixture
def fixture_adapter(monkeypatch):
    monkeypatch.setitem(ADAPTERS, "fixture", "fixture_adapter:FixtureAdapter")
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).parent))
