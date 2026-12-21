"""Query condensation: rewrite vague customer messages into standalone questions.

A small, tool-free LLM call that uses the conversation history and the
signed-in customer's own orders to resolve references ("it", "that order")
and add the policy vocabulary needed for retrieval. It never answers, never
sets identity, and falls back to the original message on any failure.

Run directly for a demo (needs ``GROQ_API_KEY``)::

    uv run --no-sync python src/rewrite.py
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from llm import get_llm

MAX_REWRITE_CHARS = 400
MAX_HISTORY_MESSAGES = 6
MAX_HISTORY_CHARS = 300

REWRITE_PROMPT = """You rewrite a customer's message into a clear, standalone question for an online store support assistant.

Use:
- Conversation history to resolve references like "it", "that order", "the last one".
- The signed-in customer's orders to add the correct order ID and product name when the message refers to a product or an earlier order.

Rules:
- Do not answer the question. Only rewrite it.
- Write it in the customer's voice ("Can I return...?"), not as a question addressed to the customer.
- Do not invent order IDs, products, dates or policy rules. Use only what is given below.
- Attach an order ID only when the customer named it or the history clearly identifies it. If it is ambiguous, keep the question general; never default to the first order.
- Keep the customer's intent and language. Make it specific enough to look up an order and search a policy.
- If the message is already clear, return it unchanged.
- Return JSON only, with no other text: {{"question": "..."}}

Conversation history:
{history}

Customer's orders:
{orders}

Current order in context: {current_order}

Customer message:
{question}"""


def _history_text(history: Sequence[BaseMessage]) -> str:
    lines: list[str] = []
    for message in list(history)[-MAX_HISTORY_MESSAGES:]:
        if isinstance(message, HumanMessage):
            role = "Customer"
        elif isinstance(message, AIMessage):
            role = "Assistant"
        else:
            continue
        content = message.content if isinstance(message.content, str) else str(message.content)
        text = " ".join(content.split())[:MAX_HISTORY_CHARS]
        if text:
            lines.append(f"{role}: {text}")
    return "\n".join(lines) if lines else "(no previous turns)"


def _orders_text(orders: Sequence[dict]) -> str:
    lines: list[str] = []
    for order in orders:
        names = ", ".join(item["name"] for item in order["items"])
        lines.append(f"- {order['order_id']} ({order['status']}): {names}")
    return "\n".join(lines) if lines else "(no orders)"


def _parse_rewrite(content: str) -> str | None:
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    question = payload.get("question")
    if not isinstance(question, str):
        return None
    return question.strip()


# Questions that already use policy vocabulary or name an order ID usually
# don't need rewriting; short/vague messages, pronouns and follow-ups do.
_ANAPHORA_RE = re.compile(
    r"\b(it|its|that|this|them|they|one|ones|same|again|back)\b",
    re.IGNORECASE,
)
_DIRECT_RE = re.compile(
    r"\b(order|return|refund|cancel|warranty|damaged|broken|exchange|"
    r"shipping|delivery|invoice|payment|loyalty|points|track|tracking|"
    r"status)\b",
    re.IGNORECASE,
)
_ORDER_ID_RE = re.compile(r"\b\d{3,}\b")


def needs_rewrite(
    question: str, history: Sequence[BaseMessage] = ()
) -> bool:
    """True when query condensation is likely to help.

    Rewrite when there is conversation history (follow-ups), when the message
    uses pronouns/deictics ("it", "that one", "send it back"), when it is
    short, or when it lacks any direct policy/order keyword. Skip clear,
    self-contained questions to save one model call.
    """
    text = " ".join(question.split())
    if not text:
        return False
    if history:
        return True
    words = text.split()
    has_anaphora = bool(_ANAPHORA_RE.search(text))
    has_direct = bool(_DIRECT_RE.search(text))
    has_order = bool(_ORDER_ID_RE.search(text))
    if has_anaphora:
        return True
    if has_direct and (has_order or len(words) >= 7):
        return False
    if len(words) <= 6:
        return True
    return not has_direct


def rewrite_question(
    question: str,
    history: Sequence[BaseMessage] = (),
    orders: Sequence[dict] = (),
    current_order: str | None = None,
) -> str:
    """Return a standalone version of ``question``; original text on failure."""
    cleaned = " ".join(question.split())
    if not cleaned:
        return question

    prompt = REWRITE_PROMPT.format(
        history=_history_text(history),
        orders=_orders_text(orders),
        current_order=current_order or "(none)",
        question=cleaned,
    )
    try:
        model = get_llm(os.environ.get("GROQ_REWRITE_MODEL") or None)
        response = model.invoke(prompt)
        content = response.content if isinstance(response.content, str) else str(response.content)
        rewritten = _parse_rewrite(content)
    except Exception:  # noqa: BLE001 - rewriting must never break a turn
        return question

    if not rewritten or len(rewritten) > MAX_REWRITE_CHARS:
        return question
    return rewritten


def main() -> None:
    from db import init_db, list_orders

    init_db()
    ravi_orders = list_orders("CUST-002")
    history = [
        HumanMessage(content="Where is my order 1006?"),
        AIMessage(
            content=(
                "Your order 1006 is in transit with BlueDart, shipped on "
                "2026-12-02. It contains a Steel Bottle."
            )
        ),
    ]
    cases = [
        ("can i send it back?", history, "1006"),
        ("something arrived broken, what now?", [], None),
        ("i dont want it anymore", [], None),
    ]
    for question, hist, current in cases:
        print(f"\nQ: {question!r}")
        print(" ->", rewrite_question(question, hist, ravi_orders, current))


if __name__ == "__main__":
    main()
