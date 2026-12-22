"""Agent tools, loop, citation guardrail and escalation (fake LLM, no API key)."""

from __future__ import annotations

import json
from datetime import date

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import agent
from retrieval import TOP_K, RetrievedClause

ASHA_ORDERS = {"1001", "1002", "1003", "1004", "1005", "1007", "1010", "1012", "1016"}
CLAUSE_TEXT = (
    "Regular items may be returned within 7 days of delivery. "
    "The return window starts on the delivery date."
)
QUOTE = "Regular items may be returned within 7 days of delivery."


def _ai(content: str = "", tool_calls: list | None = None) -> AIMessage:
    return AIMessage(content=content, tool_calls=tool_calls or [])


def _tool_call(name: str, args: dict | None = None, call_id: str = "call_1") -> dict:
    return {"name": name, "args": args or {}, "id": call_id, "type": "tool_call"}


def _final_json(answer: str = "Done.", citations: list | None = None) -> AIMessage:
    return _ai(json.dumps({"answer": answer, "citations": citations or []}))


def _clause() -> RetrievedClause:
    return RetrievedClause(
        chunk_id="returns:v2:R-1",
        doc_id="returns",
        version="2",
        clause_id="R-1",
        title="Return window",
        text=CLAUSE_TEXT,
        effective_from=20261201,
        effective_to=99991231,
        distance=0.1,
    )


class FakeLLM:
    """Scripted stand-in for the bound Groq chat model."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.bound_tools = []
        self.calls = []

    def bind_tools(self, tools):
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        if not self.responses:
            raise AssertionError("fake LLM ran out of scripted responses")
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


@pytest.fixture
def install_llm(temp_db, monkeypatch):
    """Install a scripted fake LLM; query rewriting is off unless a test enables it."""

    def install(*responses):
        fake = FakeLLM(responses)
        monkeypatch.setattr(agent, "get_llm", lambda *a, **k: fake)
        monkeypatch.setattr(agent, "needs_rewrite", lambda question, history=(): False)
        return fake

    return install


def _tool(session, name: str):
    return {t.name: t for t in agent._build_tools(session)}[name]


# --- tools: identity scoping ------------------------------------------------


def test_list_my_orders_tool_returns_only_session_customers_orders(temp_db):
    session = agent.new_session("CUST-001")

    orders = json.loads(_tool(session, "list_my_orders").invoke({}))

    ids = {order["order_id"] for order in orders}
    assert ids == ASHA_ORDERS
    assert "1006" not in ids
    assert any(line.startswith("list_my_orders()") for line in session.trace)


def test_get_order_tool_hides_foreign_order(temp_db):
    session = agent.new_session("CUST-001")

    result = json.loads(_tool(session, "get_order").invoke({"order_id": "1006"}))

    assert result == {"error": "order not found"}
    assert session.order_id is None
    assert session.as_of is None
    assert any("not found" in line for line in session.trace)


def test_get_order_tool_sets_order_and_policy_date(temp_db):
    session = agent.new_session("CUST-001")

    order = json.loads(_tool(session, "get_order").invoke({"order_id": "1005"}))

    assert order["order_id"] == "1005"
    assert session.order_id == "1005"
    assert session.as_of == "2026-11-28"  # placed_at of order 1005


def test_create_ticket_tool_rejects_foreign_order(temp_db):
    session = agent.new_session("CUST-001")

    result = json.loads(
        _tool(session, "create_ticket").invoke(
            {"reason": "damaged", "summary": "arrived broken", "order_id": "1006"}
        )
    )

    assert "error" in result
    assert "does not belong" in result["error"]
    assert temp_db.list_tickets("CUST-001") == []
    assert temp_db.list_tickets("CUST-002") == []


def test_create_ticket_tool_creates_ticket_for_session_customer(temp_db):
    session = agent.new_session("CUST-001")

    result = json.loads(
        _tool(session, "create_ticket").invoke(
            {"reason": "missing_parcel", "summary": "no movement for a month", "order_id": "1004"}
        )
    )

    assert "ticket_id" in result
    tickets = temp_db.list_tickets("CUST-001")
    assert [ticket["id"] for ticket in tickets] == [result["ticket_id"]]
    assert temp_db.list_tickets("CUST-002") == []


def test_search_policy_tool_uses_purchase_date_as_of(temp_db, monkeypatch):
    calls = []

    def fake_search(query, as_of, k=TOP_K):
        calls.append((query, as_of, k))
        return []

    monkeypatch.setattr(agent, "search_policy_fn", fake_search)
    session = agent.new_session("CUST-001")

    _tool(session, "search_policy").invoke({"query": "return window"})
    assert calls[-1] == ("return window", date.today().isoformat(), TOP_K)

    _tool(session, "get_order").invoke({"order_id": "1005"})
    _tool(session, "search_policy").invoke({"query": "return window"})
    assert calls[-1] == ("return window", "2026-11-28", TOP_K)


# --- agent loop: answers and citation guardrail -----------------------------


def test_run_agent_answers_when_citations_verify(install_llm, monkeypatch):
    monkeypatch.setattr(agent, "search_policy_fn", lambda query, as_of, k=TOP_K: [_clause()])
    fake = install_llm(
        _ai(tool_calls=[_tool_call("search_policy", {"query": "return window"})]),
        _final_json(
            "Regular items can be returned within 7 days of delivery.",
            [{"clause_id": "R-1", "quote": QUOTE}],
        ),
    )
    session = agent.new_session("CUST-001")

    result = agent.run_agent("What is the return window for regular items?", session)

    assert result.status == "answered"
    assert result.ticket_id is None
    assert [c.clause_id for c in result.citations] == ["R-1"]
    assert "7 days" in result.answer

    tool_names = {t.name for t in fake.bound_tools}
    assert tool_names == {"list_my_orders", "get_order", "search_policy", "create_ticket", "json"}
    # The tool result was fed back to the model before the final answer.
    second_call = fake.calls[1]
    assert isinstance(second_call[0], agent.SystemMessage)
    assert isinstance(second_call[-1], ToolMessage)
    assert "R-1" in second_call[-1].content


def test_run_agent_refuses_fabricated_citation(install_llm, monkeypatch, temp_db):
    monkeypatch.setattr(agent, "search_policy_fn", lambda query, as_of, k=TOP_K: [_clause()])
    install_llm(
        _ai(tool_calls=[_tool_call("search_policy", {"query": "return window"})]),
        _final_json(
            "Regular items can be returned within 30 days.",
            [{"clause_id": "R-1", "quote": "Regular items may be returned within 30 days."}],
        ),
    )
    session = agent.new_session("CUST-001")

    result = agent.run_agent("What is the return window?", session)

    assert result.status == "refused"
    assert result.answer == agent.REFUSAL_MESSAGE
    assert result.reason == "citation failed verification"
    assert result.citations == []
    assert result.ticket_id is None
    assert temp_db.list_tickets("CUST-001") == []


def test_run_agent_refuses_citation_to_clause_not_retrieved_this_turn(install_llm):
    install_llm(
        _final_json(
            "Regular items can be returned within 7 days.",
            [{"clause_id": "R-1", "quote": QUOTE}],
        )
    )
    session = agent.new_session("CUST-001")

    result = agent.run_agent("What is the return window?", session)

    assert result.status == "refused"
    assert result.reason == "citation failed verification"


# --- agent loop: escalation paths -------------------------------------------


def test_run_agent_escalates_on_unparseable_final_answer(install_llm, temp_db):
    install_llm(_ai("I think you can probably return it."))
    session = agent.new_session("CUST-001")

    result = agent.run_agent("Can I return it?", session)

    assert result.status == "escalated"
    assert result.reason == "final answer was not valid JSON"
    assert result.ticket_id is not None
    assert f"#{result.ticket_id}" in result.answer
    tickets = temp_db.list_tickets("CUST-001")
    assert len(tickets) == 1
    assert tickets[0]["reason"] == "agent_escalation"
    assert temp_db.list_tickets("CUST-002") == []


def test_run_agent_escalates_at_step_limit(install_llm, temp_db):
    responses = [
        _ai(tool_calls=[_tool_call("list_my_orders", call_id=f"call_{i}")])
        for i in range(agent.MAX_STEPS)
    ]
    fake = install_llm(*responses)
    session = agent.new_session("CUST-001")

    result = agent.run_agent("List my orders forever", session)

    assert result.status == "escalated"
    assert result.reason == "step limit reached"
    assert len(fake.calls) == agent.MAX_STEPS
    assert result.ticket_id is not None
    assert len(temp_db.list_tickets("CUST-001")) == 1


def test_run_agent_escalates_on_model_error(install_llm, temp_db):
    install_llm(RuntimeError("network down"))
    session = agent.new_session("CUST-001")

    result = agent.run_agent("Where is my order 1001?", session)

    assert result.status == "escalated"
    assert result.reason == "model call failed: network down"
    assert result.ticket_id is not None
    assert len(temp_db.list_tickets("CUST-001")) == 1


def test_run_agent_escalates_when_api_key_missing(temp_db, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("GROQ_API_KEY is not set in .env")

    monkeypatch.setattr(agent, "get_llm", boom)
    monkeypatch.setattr(agent, "needs_rewrite", lambda question, history=(): False)
    session = agent.new_session("CUST-001")

    result = agent.run_agent("Where is my order 1001?", session)

    assert result.status == "escalated"
    assert result.reason == "GROQ_API_KEY is not set in .env"
    assert result.ticket_id is not None
    assert len(temp_db.list_tickets("CUST-001")) == 1


# --- agent loop: tool-call edge cases ---------------------------------------


def test_json_tool_call_is_treated_as_final_answer(install_llm, temp_db):
    fake = install_llm(
        _ai(
            tool_calls=[
                _tool_call(
                    "json",
                    {"answer": "Hello from the json tool.", "citations": []},
                    call_id="call_json",
                )
            ]
        )
    )
    session = agent.new_session("CUST-001")

    result = agent.run_agent("Say hello", session)

    assert result.status == "answered"
    assert result.answer == "Hello from the json tool."
    assert "final answer via json tool" in result.trace
    assert result.ticket_id is None
    assert len(fake.calls) == 1  # the json call ends the loop
    assert temp_db.list_tickets("CUST-001") == []


def test_unknown_tool_is_returned_to_the_model_as_an_error(install_llm):
    fake = install_llm(
        _ai(tool_calls=[_tool_call("delete_all_orders", call_id="call_bad")]),
        _final_json("I can't do that."),
    )
    session = agent.new_session("CUST-001")

    result = agent.run_agent("Delete my orders", session)

    assert result.status == "answered"
    assert "unknown tool 'delete_all_orders'" in result.trace
    tool_messages = [m for m in fake.calls[1] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert "unknown tool 'delete_all_orders'" in tool_messages[0].content


def test_tool_argument_error_is_returned_to_the_model(install_llm):
    fake = install_llm(
        _ai(tool_calls=[_tool_call("get_order", call_id="call_missing_arg")]),
        _final_json("Please give me an order ID."),
    )
    session = agent.new_session("CUST-001")

    result = agent.run_agent("Where is my order?", session)

    assert result.status == "answered"
    tool_messages = [m for m in fake.calls[1] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert "error" in tool_messages[0].content


# --- input limits -----------------------------------------------------------


def test_question_too_long_is_refused_without_calling_the_model(install_llm):
    fake = install_llm()
    session = agent.new_session("CUST-001")

    result = agent.run_agent("x" * (agent.MAX_QUESTION_CHARS + 1), session)

    assert result.status == "refused"
    assert result.reason == "question too long"
    assert fake.calls == []


def test_empty_question_raises(install_llm):
    session = agent.new_session("CUST-001")
    with pytest.raises(ValueError, match="question must not be empty"):
        agent.run_agent("   ", session)


def test_parse_final_accepts_fenced_json_and_rejects_garbage():
    fenced = '```json\n{"answer": "ok", "citations": []}\n```'
    parsed = agent._parse_final(fenced)
    assert parsed is not None
    assert parsed.answer == "ok"
    assert agent._parse_final("not json") is None
    assert agent._parse_final('{"answer": ""}') is None
    assert agent._parse_final('["answer"]') is None


# --- query rewriting integration --------------------------------------------


def test_rewrite_is_applied_before_the_agent_runs(install_llm, monkeypatch):
    fake = install_llm(_final_json("Yes, within 7 days."))
    monkeypatch.setattr(agent, "needs_rewrite", lambda question, history=(): True)
    captured = {}

    def fake_rewrite(question, history=(), orders=(), current_order=None):
        captured["args"] = {
            "question": question,
            "orders": orders,
            "current_order": current_order,
        }
        return "Can I return order 1001 within 7 days?"

    monkeypatch.setattr(agent, "rewrite_question", fake_rewrite)
    session = agent.new_session("CUST-001")

    result = agent.run_agent("can i send it back?", session)

    assert result.status == "answered"
    assert captured["args"]["question"] == "can i send it back?"
    assert [o["order_id"] for o in captured["args"]["orders"]] == sorted(ASHA_ORDERS)
    last_message = fake.calls[0][-1]
    assert isinstance(last_message, HumanMessage)
    assert last_message.content == "Can I return order 1001 within 7 days?"
    assert any(
        line == "rewrite('can i send it back?') -> 'Can I return order 1001 within 7 days?'"
        for line in result.trace
    )


def test_rewrite_failure_falls_back_to_the_original_question(install_llm, monkeypatch):
    fake = install_llm(_final_json("Sure."))
    monkeypatch.setattr(agent, "needs_rewrite", lambda question, history=(): True)

    def broken_rewrite(*args, **kwargs):
        raise RuntimeError("rewrite down")

    monkeypatch.setattr(agent, "rewrite_question", broken_rewrite)
    session = agent.new_session("CUST-001")

    result = agent.run_agent("can i send it back?", session)

    assert result.status == "answered"
    last_message = fake.calls[0][-1]
    assert isinstance(last_message, HumanMessage)
    assert last_message.content == "can i send it back?"
    assert "rewrite failed: rewrite down" in result.trace


def test_rewrite_is_skipped_when_needs_rewrite_is_false(install_llm, monkeypatch):
    fake = install_llm(_final_json("7 days."))
    called = []
    monkeypatch.setattr(
        agent, "rewrite_question", lambda *a, **k: called.append(True) or "should not be used"
    )
    session = agent.new_session("CUST-001")

    result = agent.run_agent("What is the return window for damaged goods?", session)

    assert result.status == "answered"
    assert called == []
    assert fake.calls[0][-1].content == "What is the return window for damaged goods?"
