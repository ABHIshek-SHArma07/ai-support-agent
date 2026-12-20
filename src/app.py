"""Streamlit chat UI for the support agent.

Run from the project root::

    uv run --no-sync streamlit run src/app.py

The UI is only presentation: login only decides ``customer_id`` for the
session; identity, tools, policy dates and the citation guardrail all live
in ``agent.py`` / ``retrieval.py``.
"""

from __future__ import annotations

import os

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from agent import AgentResult, Session, new_session, run_agent
from db import authenticate, init_db, list_orders

st.set_page_config(
    page_title="Support assistant",
    page_icon="💬",
    layout="centered",
)

MAX_HISTORY_MESSAGES = 10

EXAMPLES = [
    "What orders do I have?",
    "Which of my orders has the steel bottle?",
    "What is the return window for sale items?",
    "How do I claim a warranty?",
    "Can I cancel an order that hasn't shipped yet?",
]


@st.cache_resource
def _bootstrap() -> bool:
    """Create the SQLite file once per server process."""
    init_db()
    return True


def _reset(customer_id: str) -> None:
    st.session_state.session = new_session(customer_id)
    st.session_state.messages = []
    st.session_state.history = []


def _sign_out() -> None:
    for key in ("customer", "session", "messages", "history", "pending_question"):
        st.session_state.pop(key, None)


def _ask_about_order(order_id: str) -> None:
    st.session_state["pending_question"] = f"Where is my order {order_id}?"


def _render_sources(citations: list) -> None:
    if citations:
        label = "Source" if len(citations) == 1 else f"Sources ({len(citations)})"
        with st.expander(label, expanded=False):
            for citation in citations:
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

    _render_sources(result.citations)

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

# --- login gate ----------------------------------------------------------
if "customer" not in st.session_state:
    st.title("Support assistant")
    st.caption("Sign in to see your orders and ask about them.")

    with st.form("login"):
        email = st.text_input("Email", placeholder="you@example.com")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", use_container_width=True)

    if submitted:
        customer = authenticate(email, password)
        if customer is None:
            st.error("Invalid email or password.")
        else:
            st.session_state["customer"] = customer
            _reset(customer["id"])
            st.rerun()

    st.divider()
    st.caption(
        "Demo accounts: asha@example.com / asha1234 · ravi@example.com / ravi1234"
    )
    st.stop()

customer = st.session_state["customer"]
if "session" not in st.session_state:
    _reset(customer["id"])

# --- sidebar: identity + customer's orders ------------------------------
with st.sidebar:
    st.subheader("Signed in")
    st.markdown(f"**{customer['name']}**  \n{customer['email']}")
    st.button("Sign out", on_click=_sign_out, use_container_width=True)
    st.divider()

    orders = list_orders(customer["id"])
    st.subheader(f"Your orders ({len(orders)})")
    for order_summary in orders:
        names = ", ".join(item["name"] for item in order_summary["items"])
        status = order_summary["status"].replace("_", " ")
        st.markdown(
            f"**{order_summary['order_id']}** · {status}  \n"
            f"{names}  \n"
            f"_{order_summary['placed_at']} · INR {order_summary['total_inr']:.2f}_"
        )

    if orders:
        choice = st.selectbox(
            "Ask about an order",
            options=[order_summary["order_id"] for order_summary in orders],
            key="order_pick",
        )
        st.button(
            "Ask about this order",
            on_click=_ask_about_order,
            args=(choice,),
            use_container_width=True,
        )

    st.divider()
    session: Session = st.session_state.session
    if session.order_id:
        st.caption(f"Last order: {session.order_id} (policy as of {session.as_of})")
    if not os.environ.get("GROQ_API_KEY"):
        st.error("GROQ_API_KEY is not set in .env — the agent cannot call the model.")
    st.caption(
        "Orders are scoped to the signed-in customer in SQL; the model never "
        "supplies the customer ID."
    )

# --- chat ----------------------------------------------------------------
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

typed = st.chat_input("Ask about an order or a policy…")
pending = st.session_state.pop("pending_question", None)
question = typed or pending
if question:
    _answer(question)
