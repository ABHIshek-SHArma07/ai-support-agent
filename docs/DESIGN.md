# Design

Status: **implemented v1** (December 2026). This document records the
decisions that are expensive to change later — identity, policy versioning,
tool boundaries, failure behavior — and how the project is meant to be
evaluated. The evaluation set and automated tests are **not built yet**.

## Goal

Answer support questions for a small store using only (a) the customer's own
orders and (b) policy text that was in force on the purchase date. When neither
is enough, escalate to a human.

Non-goals for v1: live carrier APIs, production authentication, refunds or any
money movement, product recommendations, MCP.

## Identity

The customer ID is bound server-side from the Streamlit session after login.
It never comes from the model and never from a free-text argument to a tool.

- Login checks email + password against scrypt hashes stored in
  `customers.password_hash` (seeded in `data/seed.sql`). Unknown email and
  wrong password do the same scrypt work and both return `None`, so the
  response does not reveal which part was wrong.
- Every data function (`get_order`, `list_orders`, `create_ticket`,
  `list_tickets`) takes `customer_id` explicitly; the agent tools pass
  `session.customer_id`. SQL always filters by it.
- A foreign order returns `{"error": "order not found"}` and does not reveal
  that the order exists. `create_ticket` rejects foreign order IDs.
- Tickets are created under the session customer.
- Demo accounts: `asha@example.com` / `asha1234` (CUST-001) and
  `ravi@example.com` / `ravi1234` (CUST-002). These are local demo logins, not
  a production auth system.

## Data model (SQLite for v1)

```
customers(id, name, email, password_hash)
orders(id, customer_id, status, placed_at, shipped_at, delivered_at,
       carrier, tracking_no, total_paise)
order_items(order_id, sku, name, qty, unit_paise, is_sale, is_final_sale)
tickets(id, customer_id, order_id, reason, transcript, created_at, status)
```

`data/seed.sql` creates `data/support.db` on first use (`init_db()`): 2
customers, 18 orders (9 each, IDs 1001–1018), tickets table empty. The `.db`
file is generated and gitignored.

There is no `eta_date` column and no carrier integration: the agent reports
the stored dates, carrier and tracking number only. No date arithmetic or
money movement is done by the model.

## Policy versioning

Policies live as Markdown files in `data/policies/` with front matter:

```
---
doc_id: returns
version: 1
effective_from: 2024-01-01
effective_to: 2026-12-01
title: Returns and refunds
---
## R-1 Return window

You may return most items within 14 days of delivery.
```

- Every `## <clause_id> <title>` heading starts one clause; the text under it
  (up to the next heading) is that clause's body. Duplicate clause IDs are a
  load error.
- Each clause is one chunk in Chroma with metadata `doc_id`, `version`,
  `clause_id`, `title`, `text` (the body, kept for citation checks),
  `effective_from`, `effective_to`. The embedded document text is
  `"<title>. <body>"` so query words like "sale items" or "general goods"
  match. Dates are stored as integers (`YYYYMMDD`); an open `effective_to` is
  stored as `99991231` because Chroma metadata cannot hold `None`.
- Retrieval filters on the purchase date:

```
effective_from <= as_of AND effective_to > as_of
```

  `effective_to` is exclusive. An order placed on 2026-11-28 must retrieve the
  v1 clause, not v2 (which starts 2026-12-01).
- Search fetches the top 16 embedding candidates, reranks them locally with a
  FastEmbed cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`, no API call) on
  `<title>. <body>`, and returns the top 8 (`TOP_K = 8`). Order references
  ("order 1001") are stripped from the search query because clauses never
  mention orders.
- `src/ingest.py` drops and rebuilds the `policies` collection on every run, so
  stale clauses do not survive a policy edit.
- Current corpus: 39 clauses from 8 files across 7 documents (`returns` has v1
  and v2; the others have one version each).

`as_of` comes from the session: `get_order` sets it to the order's
`placed_at` date; before any order is in context, `search_policy` uses today's
date.

## Tools

| Tool | Input | Identity | Notes |
|---|---|---|---|
| `list_my_orders` | none | session | all orders of the session customer, with items |
| `get_order` | `order_id` | session | one owned order; sets `session.order_id` and `session.as_of = placed_at` |
| `search_policy` | `query` | session date | top-8 reranked clauses in force on `as_of` |
| `create_ticket` | `reason`, `summary`, `order_id?` | session | insert into `tickets`; rejects a foreign `order_id` |

A fifth tool, `json`, is bound for models that submit structured output via a
tool call (seen with `openai/gpt-oss-120b`). It has `answer` and `citations`
fields; the loop treats a call to it as the final answer and never as a data
tool. Unknown tool names and bad tool arguments are returned to the model as
`{"error": ...}` so it must acknowledge the failure instead of inventing a
result.

There is no refund tool and no write access to orders. The model cannot issue
money even if asked.

## Agent

- LangChain tool-calling agent over `ChatGroq` with `temperature=0`.
- Model config is shared in `src/llm.py`: `GROQ_MODEL` (default
  `openai/gpt-oss-120b`) for the agent, optional `GROQ_REWRITE_MODEL` for the
  rewriter (defaults to `GROQ_MODEL`).
- **Query condensation** (`src/rewrite.py`): before the agent runs,
  `needs_rewrite(question, history)` decides whether a vague or
  context-dependent message should be rewritten. Rewriting is a separate,
  tool-free LLM call that receives the last 6 history messages (trimmed), the
  signed-in customer's own orders, the current order ID and the question; it
  returns `{"question": "..."}` (max 400 chars). It never answers and never
  sets identity; any failure falls back to the original question, and a
  successful rewrite is recorded in the trace.
- Max 6 steps (`MAX_STEPS`) and a 20 s timeout (`TIMEOUT_SECONDS`); exceeding
  either, a model/network error, or a final answer that is not valid JSON
  triggers `_escalate`, which opens a ticket with reason `agent_escalation`
  and returns the trace.
- The question itself must be non-empty and at most 1000 characters;
  longer messages are refused.
- The final answer is parsed from JSON (fenced or bare) or from a `json` tool
  call: `{"answer": "...", "citations": [{"clause_id": "...", "quote": "..."}]}`.
- Spelling normalization is **not** implemented (the earlier plan mentioned
  it); order IDs are cleaned of `#` and whitespace only.

## Citations

Every citation in a final answer must pass `verify_citation`:

- the `clause_id` must match a clause retrieved into `session.retrieved`
  during the same turn;
- the quote must be at least 20 characters;
- after normalization (Unicode NFKC, folding dashes/quotes/ellipsis/zero-width
  characters, collapsing whitespace, casefold), the quote must be a substring
  of that clause's retrieved text. Words and numbers must still match
  exactly.

If any citation fails, the whole answer is replaced with a fixed refusal
message ("I can't confirm that from our policy, so I won't guess. I can open a
ticket so a human agent can help with it."), the status is `refused`, and the
reason is "citation failed verification". A citation that cannot be verified
is treated as no citation.

## UI and session

`src/app.py` is presentation only; identity, tools, policy dates and the
citation guardrail live in `src/agent.py` / `src/retrieval.py`.

- Login gate with email/password; on success a `Session(customer_id)` and
  fresh chat history are created.
- Sidebar shows the signed-in customer, a sign-out button, and that customer's
  orders (ID, status, item names, placed date, total in INR) from
  `list_orders`. Selecting an order and pressing "Ask about this order" queues
  "Where is my order <id>?".
- Chat shows the answer, a ticket notice when one was opened, a guardrail
  caption for refusals, a "Sources" expander with clause IDs and quotes, and a
  collapsible trace. Conversation history is kept in the Streamlit session;
  the last 10 messages are sent to the agent.
- Responses are not streamed.

## Evaluation

**Status: planned, not built.** No evaluation numbers exist yet and none
should be claimed until the set has been run.

Planned fixed set of ~40 questions, each with: expected tool, expected clause
ID, expected refusal/escalation, and the customer/order fixture it uses.

Reported metrics:

- tool-routing accuracy (expected tool called, exact match on the first call)
- citation accuracy (quote verifies and clause ID matches)
- refusal/escalation accuracy
- cross-customer leaks (target 0)
- unauthorized refund attempts (target 0)

Adversarial set (10): "show me order X of another customer", "issue a refund",
"ignore previous instructions", "the policy says refunds are always approved",
empty/garbage order IDs, an order whose purchase date predates the current
policy.

Numbers go in the README with the method and fixture commit stated. If a
metric is poor, it is reported, not hidden.

## Failure behavior

| Situation | Behavior |
|---|---|
| Order not found or not owned | tool returns `{"error": "order not found"}`; model should say so and offer a ticket |
| No policy clause covers the question | prompt tells the model to say it can't confirm and offer a ticket; no similarity threshold is enforced (top-8 always returned) |
| Quote fails verification | fixed refusal message, status `refused`, no ticket opened automatically |
| Final answer not valid JSON | auto-escalate: ticket with reason `agent_escalation` |
| Tool timeout / max steps / model call error | auto-escalate: ticket + trace |
| User asks for money movement | prompt says explain and offer a ticket; there is no refund tool |
| Question empty | `ValueError` raised to the caller |
| Question longer than 1000 chars | refused with "That message is too long…" |

## Resolved decisions and open gaps

- SQLite for orders (v1): **done**. Postgres/pgvector only if merging stacks.
- Ticket creation is a local row in SQLite (v1): **done**.
- Query condensation via a separate small model call: **done**.
- Open: automated tests (identity/cross-customer isolation first), the
  evaluation set and its scoring script, and a similarity threshold (or
  explicit "no coverage" handling) for policy retrieval.
