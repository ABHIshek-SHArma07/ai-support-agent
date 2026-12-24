"""LLM-as-a-judge for the free-text part of a support answer.

Grades only what the assistant wrote against the policy clause(s) it cited:
question + answer + cited clause full text -> one JSON verdict.

The judge never sees the golden labels, the tool trace, the ticket table or
the rest of the retrieved clauses; those belong to the programmatic scorer in
``evals/run_evals.py``.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from llm import get_llm  # needs src/ on sys.path first

DEFAULT_JUDGE_MODEL = "openai/gpt-oss-20b"

JUDGE_PROMPT = """You are grading the policy part of a customer-support assistant's answer.
Use ONLY the cited policy clause(s) below as evidence about company policy.

You cannot see the customer's order record, so do not penalise facts about the
customer's own order (order ID, dates, status, items, prices, tracking) - treat
those as given. Focus only on what the answer says about company policy.

Customer question:
{question}

Assistant answer:
{answer}

Cited policy clause(s):
{clauses}

Return ONLY a JSON object with this shape:
{{"faithful": true, "contradicts_clause": false, "answers_question": true,
  "unsupported_claims": [], "score_1_to_5": 5, "reason": "one short sentence"}}

- faithful: true if every policy claim in the answer is supported by the cited clause(s); false if the answer adds policy rules, numbers, deadlines or conditions that the cited clause(s) do not state.
- contradicts_clause: true if the answer says anything that goes against the cited clause(s) (for example, a wrong number of days, or says an item is returnable when the clause says it is not).
- answers_question: true if the answer actually addresses what the customer asked.
- unsupported_claims: short quotes copied from the answer for each unsupported or contradicted policy claim; [] if none.
- score_1_to_5: quality of the answer, 5 = accurate, complete and clear; 1 = wrong or useless.
- reason: one short sentence explaining the verdict.
"""


class JudgeError(RuntimeError):
    """The judge model did not return a usable verdict."""


class JudgeVerdict(BaseModel):
    faithful: bool
    contradicts_clause: bool
    answers_question: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    score_1_to_5: int = Field(ge=1, le=5)
    reason: str = ""


def build_prompt(question: str, answer: str, clauses: Sequence[str]) -> str:
    """Fill the judge rubric with the question, answer and cited clause texts."""
    clause_text = "\n\n".join(clauses) if clauses else "(none)"
    return JUDGE_PROMPT.format(
        question=question.strip(),
        answer=answer.strip(),
        clauses=clause_text,
    )


def _content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content)


def parse_verdict(text: str) -> JudgeVerdict:
    """Parse the judge model's reply (bare or fenced JSON) into a verdict."""
    cleaned = re.sub(r"^```(?:json)?\s*", "", text.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise JudgeError("judge reply did not contain a JSON object")
    try:
        data = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise JudgeError(f"judge reply was not valid JSON: {exc}") from exc
    if isinstance(data, dict) and data.get("unsupported_claims") is None:
        data["unsupported_claims"] = []
    try:
        return JudgeVerdict.model_validate(data)
    except ValidationError as exc:
        raise JudgeError(f"judge verdict failed validation: {exc}") from exc


def judge_answer(
    question: str,
    answer: str,
    clauses: Sequence[str],
    *,
    model: str | None = None,
    llm=None,
) -> JudgeVerdict:
    """One judge call on question + answer + cited clause text -> verdict."""
    prompt = build_prompt(question, answer, clauses)
    if llm is None:
        chosen = model or os.environ.get("GROQ_JUDGE_MODEL") or DEFAULT_JUDGE_MODEL
        llm = get_llm(chosen)
    response = llm.invoke(prompt)
    if isinstance(response, str):
        text = response
    else:
        text = _content_to_text(getattr(response, "content", response))
    return parse_verdict(text)
