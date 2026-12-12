# AI Customer Support Assistant

A tool-using support agent for a small online store: answers order, policy and
product questions, and hands real problems to a human.

**Status: scaffolding.** No application code yet — this commit is the plan and
repo skeleton. The README will be updated as features land, and any claim below
is a target, not a result.

Design decisions (identity, policy versioning, tool boundaries) and the eval
spec: [docs/DESIGN.md](docs/DESIGN.md).

## What it does

- Answers questions about orders, company policies and products.
- Tracks packages and explains the estimated arrival date.
- Quotes the policy clause it relied on.
- Opens a support ticket and hands off when a person should take over.
- Says "I don't know" (or escalates) instead of guessing.

## How it works

1. The customer question is normalized (spelling only — order IDs and emails
   are never rewritten).
2. A LangChain agent chooses tools:
   - **Policy search (RAG)** — Chroma + FastEmbed, filtered by the policy that
     was in force on the order's purchase date.
   - **Order lookup** — status, location, items, estimated arrival.
   - **Support ticket** — creates a handoff record with the transcript.
3. The model answers from tool results only, with a clause-level citation. The
   quote is checked against the retrieved text before it is shown.
4. Estimated arrival dates and any money movement are computed by code, never
   written by the model.

## Safeguards

- Identity comes from the server-side session, not from the model or a text
  field. Order queries are always scoped to the logged-in customer.
- There is no refund/write tool in the agent's toolset.
- Missing evidence → refuse or escalate; never invent a policy or a date.
- Agent run is capped by max steps and a timeout.

## Stack

Python 3.12, LangChain, Chroma, FastEmbed, Groq, Streamlit, SQLite (demo data).
No MCP in this version.

## Planned layout

```
app.py                     Streamlit UI
src/support_agent/
  agent.py                 agent, prompt, step limits
  tools/orders.py          order lookup (session-scoped)
  tools/tickets.py         ticket creation
  rag/ingest.py            policy chunking + Chroma index
  rag/retrieve.py          date-filtered retrieval + citation checks
  db.py                    SQLite schema + seed loader
data/policies/*.md         versioned policy documents
data/seed.sql              demo customers, orders, tickets
evals/                     question set + scoring script
tests/                     unit tests
```

## Evaluation plan

A fixed set of ~40 questions, each with an expected tool, an expected policy
clause, and whether the agent should refuse or escalate. Reported metrics:

- tool-routing accuracy
- clause-citation accuracy (quote must exist in retrieved text)
- refusal/escalation accuracy
- cross-customer leaks and unauthorized refund attempts (target: 0)

These numbers go in the README when the eval runs, with the method stated.

## Setup

Not runnable yet. Setup steps and dependency commands will be added with the
first code commit.

## License

MIT — see [LICENSE](LICENSE).
