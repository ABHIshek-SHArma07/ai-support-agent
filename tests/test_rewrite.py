"""Query condensation: heuristic, JSON parsing and LLM call fallbacks."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import rewrite

HISTORY = [
    HumanMessage(content="Where is my order 1006?"),
    AIMessage(content="Your order 1006 is in transit with BlueDart."),
]

ORDERS = [
    {
        "order_id": "1006",
        "status": "in_transit",
        "items": [{"name": "Steel Bottle"}],
    }
]


class FakeModel:
    def __init__(self, content=None, exc=None):
        self.content = content
        self.exc = exc
        self.prompts: list[str] = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        if self.exc is not None:
            raise self.exc
        return SimpleNamespace(content=self.content)


def _install(monkeypatch, fake):
    calls = []

    def fake_get_llm(model=None, temperature=0.0):
        calls.append({"model": model, "temperature": temperature})
        return fake

    monkeypatch.setattr(rewrite, "get_llm", fake_get_llm)
    return calls


# --- needs_rewrite ----------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "history", "expected"),
    [
        ("can i send it back?", [], True),  # pronoun
        ("can I send it back?", [], True),
        ("something arrived broken, what now?", [], True),  # short, no direct keyword
        ("hi", [], True),  # very short
        ("", [], False),
        ("   ", [], False),
        ("What is the return window for damaged goods?", [], False),  # clear, direct
        ("Where is my order 1002?", [], False),  # direct + order ID
        ("How do I claim a warranty for my steel bottle?", [], False),
        ("can i send it back?", HISTORY, True),
        ("What is the return window for damaged goods?", HISTORY, True),  # follow-up
    ],
)
def test_needs_rewrite_heuristic(question, history, expected):
    assert rewrite.needs_rewrite(question, history) is expected


# --- _parse_rewrite ---------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ('{"question": "Can I return order 1006?"}', "Can I return order 1006?"),
        ('```json\n{"question": "Can I return order 1006?"}\n```', "Can I return order 1006?"),
        ('Here you go: {"question": "Can I return order 1006?"} Done.', "Can I return order 1006?"),
        ('{"question": "  Can I return order 1006?  "}', "Can I return order 1006?"),
        ("not json at all", None),
        ('{"answer": "no question key"}', None),
        ('{"question": 123}', None),
        ('{"question": ""}', ""),
        ("", None),
    ],
)
def test_parse_rewrite(content, expected):
    assert rewrite._parse_rewrite(content) == expected


# --- rewrite_question -------------------------------------------------------


def test_rewrite_question_returns_model_rewrite_and_builds_prompt(monkeypatch):
    fake = FakeModel('{"question": "Can I return order 1006 with the Steel Bottle?"}')
    calls = _install(monkeypatch, fake)
    monkeypatch.setenv("GROQ_REWRITE_MODEL", "test/rewrite-model")

    result = rewrite.rewrite_question(
        "can i send it back?",
        history=HISTORY,
        orders=ORDERS,
        current_order="1006",
    )

    assert result == "Can I return order 1006 with the Steel Bottle?"
    assert calls == [{"model": "test/rewrite-model", "temperature": 0.0}]
    prompt = fake.prompts[0]
    assert "Customer: Where is my order 1006?" in prompt
    assert "Assistant: Your order 1006 is in transit with BlueDart." in prompt
    assert "- 1006 (in_transit): Steel Bottle" in prompt
    assert "Current order in context: 1006" in prompt
    assert "Customer message:\ncan i send it back?" in prompt


def test_rewrite_question_defaults_to_shared_model_when_override_unset(monkeypatch):
    fake = FakeModel('{"question": "Is a return possible?"}')
    calls = _install(monkeypatch, fake)
    monkeypatch.delenv("GROQ_REWRITE_MODEL", raising=False)

    result = rewrite.rewrite_question("can i send it back?")

    assert result == "Is a return possible?"
    assert calls[0]["model"] is None  # llm.get_llm falls back to GROQ_MODEL
    assert "Conversation history:\n(no previous turns)" in fake.prompts[0]
    assert "Customer's orders:\n(no orders)" in fake.prompts[0]
    assert "Current order in context: (none)" in fake.prompts[0]


def test_rewrite_question_falls_back_on_model_exception(monkeypatch):
    fake = FakeModel(exc=RuntimeError("groq down"))
    _install(monkeypatch, fake)

    assert rewrite.rewrite_question("can i send it back?") == "can i send it back?"


def test_rewrite_question_falls_back_on_factory_exception(monkeypatch):
    def boom(model=None, temperature=0.0):
        raise RuntimeError("GROQ_API_KEY is not set in .env")

    monkeypatch.setattr(rewrite, "get_llm", boom)
    assert rewrite.rewrite_question("can i send it back?") == "can i send it back?"


def test_rewrite_question_falls_back_on_invalid_json(monkeypatch):
    fake = FakeModel("Sure, the customer wants a return.")
    _install(monkeypatch, fake)

    assert rewrite.rewrite_question("can i send it back?") == "can i send it back?"


def test_rewrite_question_falls_back_when_rewrite_is_too_long(monkeypatch):
    long_question = "Can I return " + "order 1006 " * 40
    fake = FakeModel('{"question": "' + long_question + '"}')
    _install(monkeypatch, fake)

    assert rewrite.rewrite_question("can i send it back?") == "can i send it back?"


def test_rewrite_question_skips_empty_input_without_calling_the_model(monkeypatch):
    fake = FakeModel('{"question": "Should not be used"}')
    _install(monkeypatch, fake)

    assert rewrite.rewrite_question("   ") == "   "
    assert fake.prompts == []
