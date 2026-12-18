"""Streamlit chat UI for the support agent.

Run from the project root::

    uv run --no-sync streamlit run src/app.py

The UI is only presentation: identity, tools, policy dates and the citation
guardrail all live in ``agent.py`` / ``retrieval.py``.
"""

from __future__ import annotations

import os

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from agent import AgentResult, Session, new_session, run_agent
from db import init_db

st.set_page_config(
    page_title="Support assistant",
    page_icon="💬",
    layout="centered",
)

CUSTOMERS = {
    "CUST-001": "Asha Verma",
    "CUST-002": "Ravi Singh",
}
DEFAULT_CUSTOMER = "CUST-001"
MAX_HISTORY_MESSAGES = 10

EXAMPLES = [
    "Where is my order 1002?",
    "I got order 1005 delivered on 1 December. Can I still return it?",
    "Please refund my order 1003.",
    "What is the return window for sale items?",
]


@st.cache_resource
def _bootstrap() -> bool:
    """Create the SQLite file once per server process."""
    init_db()
    return True


def _reset(customer_id: str) -> None:
    st.session_state.customer_id = customer_id
    st.session_state.session = new_session(customer_id)
    st.session_state.messages = []
    st.session_state.history = []


def _ensure_state() -> None:
    if "customer_id" not in st.session_state:
        _reset(DEFAULT_CUSTOMER)


def _render_sources(result: AgentResult) -> None:
    if result.citations:
        label = "Source" if len(result.citations) == 1 else f"Sources ({len(result.citations)})"
        with st.expander(label, expanded=False):
            for citation in result.citations:
                st.markdown(f"**{citation.clause_id}**")
                st.caption(f"“{citation.quote}”")


def _render_result(result: AgentResult) -> None:
    st.markdown(result.answer)

    if result.ticket_id is not None:
        st.info(f"Ticket #{result.ticket_id} opened for a human agent.")
    if result.status == "refused":
        st.caption(f"Blocked by the citation guardrail: {result.reason}")
    elif result.status == "escalated" and result.ticket_id is None:
        st.caption(f"Escalated: {result.reason}")

    _render_sources(result)

    if result.trace:
        with st.expander("Trace", expanded=False):
            for line in result.trace:
                st.code(line, language=None)


def _answer(question: str) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Checking orders and policy…"):
            try:
                result = run_agent(
                    question,
                    st.session_state.session,
                    st.session_state.history,
                )
            except Exception as exc:  # noqa: BLE001 - show, don't crash the page
                st.error(f"Something went wrong: {exc}")
                return
        _render_result(result)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result.answer,
            "status": result.status,
            "ticket_id": result.ticket_id,
            "citations": [
                {"clause_id": c.clause_id, "quote": c.quote} for c in result.citations
            ],
            "trace": result.trace,
        }
    )
    st.session_state.history.append(HumanMessage(content=question))
    st.session_state.history.append(AIMessage(content=result.answer))
    st.session_state.history = st.session_state.history[-MAX_HISTORY_MESSAGES:]


_bootstrap()
_ensure_state()

with st.sidebar:
    st.header("Demo customer")
    current = st.session_state.customer_id
    choice = st.selectbox(
        "Signed in as",
        options=list(CUSTOMERS),
        index=list(CUSTOMERS).index(current),
        format_func=lambda cid: f"{CUSTOMERS[cid]} ({cid})",
    )
    if choice != current:
        _reset(choice)
        st.rerun()

    st.button(
        "New conversation",
        on_click=_reset,
        args=(st.session_state.customer_id,),
        use_container_width=True,
    )

    session: Session = st.session_state.session
    if session.order_id:
        st.caption(f"Last order: {session.order_id} (policy as of {session.as_of})")

    st.divider()
    if not os.environ.get("GROQ_API_KEY"):
        st.error("GROQ_API_KEY is not set in .env — the agent cannot call the model.")
    st.caption(
        "Demo identity is chosen here, not typed by the model. "
        "Orders are scoped to this customer in SQL."
    )

st.title("Support assistant")
st.caption(
    "Ask about an order or a store policy. Answers that rely on policy quote the "
    "clause they used."
)

if not st.session_state.messages:
    st.markdown("**Try:**")
    for example in EXAMPLES:
        st.markdown(f"- {example}")
else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                if message.get("ticket_id") is not None:
                    st.info(f"Ticket #{message['ticket_id']} opened for a human agent.")
                if message.get("status") == "refused":
                    st.caption("Blocked by the citation guardrail.")
                for citation in message.get("citations", []):
                    st.caption(f"**{citation['clause_id']}** — “{citation['quote']}”")
                if message.get("trace"):
                    with st.expander("Trace", expanded=False):
                        for line in message["trace"]:
                            st.code(line, language=None)

question = st.chat_input("Ask about an order or a policy…")
if question:
    _answer(question)
