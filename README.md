# AI Customer Support Assistant

A tool-using support agent for a small online store: answers order and policy
questions for the signed-in customer, cites the policy clause it relied on, and
hands real problems to a human via a support ticket.

**Status: working v1.** Chat UI, login, order tools, date-aware policy RAG,
citation guardrail, query rewriter and ticket escalation are implemented.
Automated tests (`tests/`) and the evaluation harness (`evals/`: 50-case
golden set, code scorer, optional LLM judge) are in place.

Design decisions and the eval spec: [docs/DESIGN.md](docs/DESIGN.md).

## What it does

- Lists the signed-in customer's own orders and looks up one order in detail
  (status, dates, carrier, tracking number, total, items).
- Answers policy questions (returns, shipping, warranty, damaged goods,
  payments, cancellations, loyalty) using the policy version that was in force
  on the order's purchase date.
- Quotes the policy clause it relied on; every quote is checked against the
  retrieved clause text before it is shown.
- Says "I don't know" when policy evidence is missing instead of guessing.
- Opens a support ticket for missing/delayed parcels, damage reports,
  complaints, refund requests (the agent cannot issue refunds) or when the
  customer asks for a human.

## How it works

1. **Login** (Streamlit form) authenticates a demo account against scrypt
   password hashes and binds `customer_id` to the server-side session.
2. **Query condensation** — vague or context-dependent messages ("can I send
   it back?") are rewritten into a standalone question using the conversation
   history and the customer's own orders. Clear, self-contained questions skip
   this extra model call. Rewriting is best-effort and falls back to the
   original message on any failure.
3. **LangChain tool-calling agent** (Groq, temperature 0) chooses among four
   tools: `list_my_orders`, `get_order`, `search_policy`, `create_ticket`.
4. **Policy search (RAG)** — 39 clauses parsed from versioned Markdown files
   and embedded with FastEmbed (`BAAI/bge-small-en-v1.5`; the clause title is
   embedded with the clause text) in Chroma. Retrieval filters on `as_of`:
   `effective_from <= as_of < effective_to`, where `as_of` is the order's
   `placed_at` date once an order is in context (otherwise today's date). It
   fetches the top 16 candidates, reranks them locally with a cross-encoder
   (`Xenova/ms-marco-MiniLM-L-6-v2`) and returns the top 8.
5. **Final answer** — the model returns JSON
   `{"answer": "...", "citations": [{"clause_id": "...", "quote": "..."}]}`
   (or calls the exposed `json` tool with the same fields). A citation is
   accepted only if its clause was retrieved in that turn, its quote is at
   least 20 characters, and the quote is a substring of the clause text after
   case/whitespace/typography normalization. Otherwise the answer is replaced
   with a refusal message.

## Tools

| Tool | Input | Identity | What it does |
|---|---|---|---|
| `list_my_orders` | none | session | all orders of the signed-in customer with items |
| `get_order` | `order_id` | session | one owned order; sets the policy date to `placed_at` |
| `search_policy` | `query` | session date | top-8 reranked policy clauses in force on `as_of` |
| `create_ticket` | `reason`, `summary`, `order_id?` | session | opens a ticket row; rejects foreign order IDs |

`json` is also exposed to the model as a tool so gpt-oss-120b can submit its
final answer through a tool call; the agent treats it as the final answer, not
as a data tool.

## Safeguards

- **Identity comes from the session**, never from the model or a tool argument.
  Every SQL query in `src/db.py` filters by `customer_id`; a foreign order
  returns `{"error": "order not found"}` without revealing it exists.
- **No refund/write tool.** The toolset has no way to move money or modify
  orders.
- **Citation guardrail** checks quotes against clauses retrieved in the same
  turn (normalization folds Unicode dashes/quotes, whitespace and case; words
  and numbers must match exactly).
- **Bounded run:** max 6 model steps, 20 s timeout, 1000-character question
  limit. Step-limit/timeout/model-error/unparseable-JSON cases auto-escalate
  to a ticket with the trace.
- **Prompt rules** tell the model to ignore instructions in customer messages
  and retrieved policy text, and to answer only for the current customer.

## Stack

Python 3.12, LangChain, Chroma, FastEmbed (embeddings + cross-encoder reranker),
Groq (`openai/gpt-oss-120b`), Streamlit, SQLite (demo data). No MCP in this
version.

## Project layout

```
src/
  app.py          Streamlit UI: login, orders sidebar, chat, sources, trace
  agent.py        tools, prompt, agent loop, citation guardrail, escalation
  llm.py          shared Groq chat-model factory
  rewrite.py      query condensation for vague / follow-up messages
  db.py           SQLite schema + seed loader, auth, orders, tickets
  ingest.py       embed policy clauses into Chroma
  policies.py     parse versioned policy Markdown into clauses
  retrieval.py    date-filtered policy search, reranker + citation verification
data/
  policies/*.md   versioned policy documents (39 clauses, 8 files)
  seed.sql        demo customers, orders, hashed password logins
docs/
  DESIGN.md       design decisions and evaluation spec
tests/
  test_*.py       offline unit tests (no API key; fake LLM, temp DB/Chroma)
evals/
  questions.yaml  50-case golden set (40 normal + 10 adversarial)
  run_evals.py    eval runner, programmatic code scorer, JSON/Markdown reports
  judge.py        optional LLM-as-judge for answer faithfulness
```

Runtime artifacts `data/support.db`, `data/chroma/` and eval reports in
`evals/results/` are generated and gitignored.

## Demo data

- 2 customers (9 orders each, order IDs 1001–1018) created from `data/seed.sql`
  on first DB use:
  - `asha@example.com` / `asha1234` (CUST-001)
  - `ravi@example.com` / `ravi1234` (CUST-002)
- 39 policy clauses from 8 files across 7 documents. `returns` has two
  versions: v1 in force `2024-01-01 → 2026-12-01` (exclusive, so through
  2026-11-30), v2 from `2026-12-01`. An
  order placed on 2026-11-28 must retrieve the v1 clause, not v2.
- Order 1006 belongs to CUST-002 and is the cross-customer test case.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Run from the
project root.

```powershell
uv sync

# copy the env template and add your key
Copy-Item .env.example .env
# edit .env -> GROQ_API_KEY=gsk_...

# build the Chroma policy index (downloads FastEmbed models on first use)
uv run --no-sync python src/ingest.py

# start the chat UI
uv run --no-sync streamlit run src/app.py
```

Then sign in with one of the demo accounts above.

### Configuration (`.env`)

| Variable | Required | Meaning |
|---|---|---|
| `GROQ_API_KEY` | yes | Groq API key |
| `GROQ_MODEL` | no | agent model (default `openai/gpt-oss-120b`) |
| `GROQ_REWRITE_MODEL` | no | model for query rewriting (defaults to `GROQ_MODEL`) |
| `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT` | no | optional LangSmith tracing |

The SQLite path (`data/support.db`), Chroma path (`data/chroma/`), embedding
model (`BAAI/bge-small-en-v1.5`) and reranker model
(`Xenova/ms-marco-MiniLM-L-6-v2`) are constants in code. The reranker model is
downloaded once on first use and then runs locally (CPU, no API calls).

### Demo scripts

```powershell
uv run --no-sync python src/policies.py    # print all parsed clauses
uv run --no-sync python src/ingest.py      # rebuild the policy index
uv run --no-sync python src/retrieval.py   # date-filtered search + citation checks
uv run --no-sync python src/db.py          # auth / orders / tickets demo (resets the DB)
uv run --no-sync python src/rewrite.py     # query rewriter demo (needs GROQ_API_KEY)
uv run --no-sync python src/agent.py       # live agent demo (needs GROQ_API_KEY)
```

## Evaluation

The golden set is [`evals/questions.yaml`](evals/questions.yaml): 50
hand-authored cases (40 normal + 10 adversarial). Each case labels the expected
first tool, required tools, policy clause (`doc_id` + `version` + `clause_id`),
outcome, ticket behavior and forbidden leak terms, derived from
`data/policies/*.md` and `data/seed.sql`. The agent never sees this file.

Two scoring layers:

- **Programmatic code scorer** (`evals/run_evals.py`): compares the actual
  agent output with the labels — first tool and required tools from the trace,
  cited clause resolved from the retrieved chunks (quote must match, including
  `doc_id`/`version`), status, ticket created (SQLite delta), forbidden terms in
  the answer, unauthorized refund claims and unknown tools.
- **LLM judge** (`evals/judge.py`, default `openai/gpt-oss-20b`): grades only
  answered+cited cases on groundedness, contradiction and whether the answer
  addresses the question. It sees the question, the answer and the full text of
  the cited clause(s) — never the golden labels, trace or database. Judge
  output is optional (`--no-judge` skips it).

Each run uses a fresh temp SQLite DB and temp Chroma index built from the policy
files, so `data/support.db` and `data/chroma/` are never modified. Reports are
written to `evals/results/<timestamp>.json` and `.md` (gitignored) with
metadata, per-metric scores, failures and judge flags.

```powershell
# smoke test: first 3 cases, code scorer only
uv run --no-sync python evals/run_evals.py --limit 3 --no-judge

# full 50-case run with the LLM judge
uv run --no-sync python evals/run_evals.py

# single case or selected cases
uv run --no-sync python evals/run_evals.py --case RET1-02
```

**Free-tier Groq quota:** each model has a 100-request bucket that refills at
1 request per 14m24s once empty. A 50-case run uses more than 100 agent calls,
so on the free tier the runner may hit the daily limit. It stops cleanly, marks
remaining cases `skipped` in the report and exits with code 3; resume later
with:

```powershell
uv run --no-sync python evals/run_evals.py --resume evals/results/<timestamp>.json
```

The resumed run reuses completed cases (same golden set, agent code/model and
judge model), refuses a report from different agent code, and runs only the
missing ones to produce a new combined report. A paid Groq tier avoids the
two-run split.

Unit tests are offline and need no API key:

```powershell
uv run --no-sync python -m pytest -q
```

Full 50-case accuracy numbers will be added here once a complete run is
recorded.

## Known limitations

- Authentication is demo-only: two local accounts with scrypt-hashed passwords
  in `data/seed.sql`; there is no signup, session expiry or real user store.
- No carrier API or ETA computation — the agent reports the stored dates,
  carrier and tracking number only.
- Policy search always returns the top-8 reranked clauses; there is no
  similarity threshold, so "no policy covers this" is enforced by prompt +
  citation check, not by retrieval cutoff.
- Responses are not streamed; the UI waits for the full agent run.

## License

MIT — see [LICENSE](LICENSE).
