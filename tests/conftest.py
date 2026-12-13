import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def pytest_configure(config):
    config.addinivalue_line("markers", "integration: needs real models (Docling, EasyOCR, embeddings); slow")


@pytest.fixture
def settings_override(monkeypatch):
    """Temporarily override attributes on the global settings object."""
    from config import settings

    def apply(**values):
        for key, value in values.items():
            monkeypatch.setattr(settings, key, value)
        return settings

    return apply


@pytest.fixture(autouse=True)
def neutral_llm_switches(monkeypatch):
    """.env may turn on LLM_LOCAL_ONLY or turn off the judge: tests start from neutral values
    (API providers allowed, judge on) and opt into the other value explicitly."""
    from config import settings

    monkeypatch.setattr(settings, "LLM_LOCAL_ONLY", False)
    monkeypatch.setattr(settings, "JUDGE_ENABLED", True)
