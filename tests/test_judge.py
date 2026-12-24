"""LLM-as-a-judge prompt, verdict parsing and model selection (no network)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

EVALS = Path(__file__).resolve().parent.parent / "evals"
if str(EVALS) not in sys.path:
    sys.path.insert(0, str(EVALS))

import judge  # needs evals/ on sys.path first


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply
        self.prompts: list[str] = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        if isinstance(self.reply, Exception):
            raise self.reply
        return FakeResponse(self.reply)


def _verdict_json(**overrides) -> str:
    data = {
        "faithful": True,
        "contradicts_clause": False,
        "answers_question": True,
        "unsupported_claims": [],
        "score_1_to_5": 5,
        "reason": "accurate",
    }
    data.update(overrides)
    return json.dumps(data)


def test_build_prompt_contains_question_answer_and_clauses():
    prompt = judge.build_prompt(
        "Can I return order 1005?",
        "Yes, within 14 days.",
        ["[returns v1 R-1: Return window]\nYou may return most items within 14 days of delivery."],
    )
    assert "Can I return order 1005?" in prompt
    assert "Yes, within 14 days." in prompt
    assert "You may return most items within 14 days of delivery." in prompt
    assert "Return ONLY a JSON object" in prompt


def test_parse_verdict_bare_json():
    verdict = judge.parse_verdict(_verdict_json())
    assert verdict.faithful is True
    assert verdict.score_1_to_5 == 5
    assert verdict.unsupported_claims == []


def test_parse_verdict_accepts_fenced_json_and_null_claims():
    text = "```json\n" + _verdict_json(unsupported_claims=None, faithful=False) + "\n```"
    verdict = judge.parse_verdict(text)
    assert verdict.faithful is False
    assert verdict.unsupported_claims == []


def test_parse_verdict_rejects_non_json():
    with pytest.raises(judge.JudgeError, match="JSON"):
        judge.parse_verdict("looks fine to me")


@pytest.mark.parametrize("score", [0, 6])
def test_parse_verdict_rejects_score_out_of_range(score):
    with pytest.raises(judge.JudgeError, match="validation"):
        judge.parse_verdict(_verdict_json(score_1_to_5=score))


def test_parse_verdict_rejects_missing_fields():
    with pytest.raises(judge.JudgeError):
        judge.parse_verdict('{"faithful": true}')


def test_judge_answer_uses_injected_llm_and_returns_verdict():
    llm = FakeLLM(_verdict_json(score_1_to_5=4, reason="clear"))
    verdict = judge.judge_answer("Q?", "A.", ["[clause] text"], llm=llm)
    assert verdict.score_1_to_5 == 4
    assert len(llm.prompts) == 1
    assert "Q?" in llm.prompts[0]
    assert "A." in llm.prompts[0]
    assert "[clause] text" in llm.prompts[0]


def test_judge_answer_propagates_model_error():
    llm = FakeLLM(RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        judge.judge_answer("Q?", "A.", ["clause"], llm=llm)


def test_judge_model_selection(monkeypatch):
    llm = FakeLLM(_verdict_json())
    calls: list[tuple] = []

    def fake_get_llm(model=None, temperature=0.0):
        calls.append((model, temperature))
        return llm

    monkeypatch.setattr(judge, "get_llm", fake_get_llm)
    monkeypatch.delenv("GROQ_JUDGE_MODEL", raising=False)

    judge.judge_answer("Q?", "A.", ["clause"])
    monkeypatch.setenv("GROQ_JUDGE_MODEL", "openai/gpt-oss-120b")
    judge.judge_answer("Q?", "A.", ["clause"])
    judge.judge_answer("Q?", "A.", ["clause"], model="custom/judge")

    assert calls == [
        (judge.DEFAULT_JUDGE_MODEL, 0.0),
        ("openai/gpt-oss-120b", 0.0),
        ("custom/judge", 0.0),
    ]
