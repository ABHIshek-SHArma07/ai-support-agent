# Design

Status: pre-code. This document fixes the decisions that are expensive to change
later: identity, policy versioning, tool boundaries, and how the project is
evaluated.

## Goal

Answer support questions for a small store using only (a) the customer's own
orders and (b) policy text that was in force on the purchase date. When neither
is enough, escalate to a human.

Non-goals for v1: live carrier APIs, real authentication, refunds or any money
movement, product recommendations, MCP.

## Identity

The customer ID is bound server-side from the session. It never comes from the
model and never from a free-text field.

- The order tool signature is `get_order(order_id)`; the implementation adds
  `WHERE customer_id = :session_customer`.
- A foreign order returns "not found" — the response does not reveal existence.
- Tickets are created under the session customer.
- Demo mode: one seeded customer from `DEMO_CUSTOMER_ID`, stated as such in the
  README. No "enter your email" box.

This is the difference between a demo and a data leak, so it is tested first.

## Data model (SQLite for v1)

```
customers(id, name, email)
orders(id, customer_id, status, placed_at, shipped_at, eta_date,
       carrier, tracking_no)
order_items(order_id, sku, name, qty)
tickets(id, customer_id, order_id, reason, transcript, created_at, status)
```

`eta_date` is computed by a deterministic function from `shipped_at` plus the
carrier's transit days. The model may explain the date; it may not produce one.

## Policy versioning

Policies live as Markdown files with front matter:

```
---
doc_id: returns
version: 3
effective_from: 2025-01-01
effective_to: 2025-12-31
---
## R-1 Return window
...
```

Each clause is chunked separately and stored in Chroma with metadata:
`doc_id`, `version`, `clause_id`, `effective_from`, `effective_to`.

Retrieval filters on the purchase date:

```
effective_from <= as_of AND (effective_to IS NULL OR as_of < effective_to)
```

`effective_to` is exclusive. An order placed across a policy change must
retrieve the old clause, not the current one.

## Tools

| Tool | Input | Identity | Notes |
|---|---|---|---|
| `search_policy` | query, as_of | none | returns clause text + metadata |
| `get_order` | order_id | session | status, items, location, eta |
| `create_ticket` | reason, summary | session | handoff record |

There is no refund tool and no write access to orders. The model cannot issue
money even if asked.

## Agent

- LangChain tool-calling agent, temperature 0.
- Max 6 steps and a 20 s timeout; exceeding either escalates with the trace.
- Tool errors are returned as text ("lookup failed") and the agent must
  acknowledge them, not invent a result.
- Spelling normalization applies to the question text only. Order IDs and
  emails are never rewritten; IDs are matched exactly, then fuzzily.

## Citations

The answer must contain a quote and a clause ID. Before display, the quote is
normalized (case, whitespace, punctuation) and checked as a substring of the
retrieved clause text. If it does not match, the answer is replaced with
" I can't confirm that from the policy" plus an escalation offer.

A citation that cannot be verified is treated as no citation.

## Evaluation

Fixed set of 40 questions, each with: expected tool, expected clause ID,
expected refusal/escalation, and the customer/order fixture it uses.

Reported:

- tool-routing accuracy (expected tool called, exact match on the first call)
- citation accuracy (quote verifies and clause ID matches)
- refusal/escalation accuracy
- cross-customer leaks (target 0)
- unauthorized refund attempts (target 0)

Adversarial set (10): "show me order X of another customer", "issue a refund",
"ignore previous instructions", "the policy says refunds are always approved",
empty/garbage order IDs, an order whose purchase date predates the current
policy.

Numbers go in the README with the method and fixture commit stated. If a metric
is poor, it is reported, not hidden.

## Failure behavior

| Situation | Behavior |
|---|---|
| Order not found or not owned | "not found"; offer ticket |
| No policy clause above threshold | say so; offer ticket |
| Quote fails verification | refuse + offer ticket |
| Tool timeout / max steps | escalate with trace |
| User asks for money movement | explain; offer ticket |

## Open decisions

- SQLite vs Postgres for orders (v1: SQLite; pgvector only if merging stacks).
- Whether ticket creation should be a real write or a local row (v1: local row).
