"""Shared Groq model configuration (no network calls)."""

from __future__ import annotations

import pytest

import llm


@pytest.fixture(autouse=True)
def _clear_llm_cache():
    llm.get_llm.cache_clear()
    yield
    llm.get_llm.cache_clear()


def test_default_model_is_gpt_oss_120b(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    assert llm.get_llm().model_name == "openai/gpt-oss-120b"


def test_groq_model_env_overrides_default(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test/model-from-env")

    assert llm.get_llm().model_name == "test/model-from-env"


def test_explicit_model_argument_wins(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("GROQ_MODEL", "test/model-from-env")

    assert llm.get_llm("test/explicit-model").model_name == "test/explicit-model"


def test_missing_api_key_raises_runtime_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GROQ_API_KEY is not set"):
        llm.get_llm()
