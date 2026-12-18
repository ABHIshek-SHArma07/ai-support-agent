"""Policy retrieval tool and citation verification.

``search_policy(query, as_of)`` returns the clauses in force on ``as_of``,
ranked by embedding similarity. ``verify_citation`` checks that a quoted
citation really appears in a clause retrieved in the same turn.

Run directly for a demo::

    uv run --no-sync python src/retrieval.py
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from langchain_chroma import Chroma

from ingest import CHROMA_PATH, COLLECTION, FastEmbed, date_int

TOP_K = 4
MIN_QUOTE_CHARS = 20

_store: Chroma | None = None


def _get_store() -> Chroma:
    global _store
    if _store is None:
        _store = Chroma(
            collection_name=COLLECTION,
            embedding_function=FastEmbed(),
            persist_directory=str(CHROMA_PATH),
        )
    return _store


@dataclass(frozen=True)
class RetrievedClause:
    chunk_id: str
    doc_id: str
    version: str
    clause_id: str
    title: str
    text: str
    effective_from: int
    effective_to: int
    distance: float


@dataclass(frozen=True)
class Citation:
    clause_id: str
    quote: str


def _as_of_int(as_of: str | date) -> int:
    parsed = date.fromisoformat(as_of) if isinstance(as_of, str) else as_of
    return date_int(parsed.isoformat())


def _to_clause(document, distance: float) -> RetrievedClause:
    meta = document.metadata
    return RetrievedClause(
        chunk_id=f"{meta['doc_id']}:v{meta['version']}:{meta['clause_id']}",
        doc_id=meta["doc_id"],
        version=meta["version"],
        clause_id=meta["clause_id"],
        title=meta["title"],
        text=document.page_content,
        effective_from=meta["effective_from"],
        effective_to=meta["effective_to"],
        distance=float(distance),
    )


def search_policy(
    query: str, as_of: str | date, k: int = TOP_K
) -> list[RetrievedClause]:
    """Top-k policy clauses in force on ``as_of`` for ``query``."""
    if not query.strip():
        raise ValueError("query must not be empty")
    hits = _get_store().similarity_search_with_score(
        query,
        k=k,
        filter={
            "$and": [
                {"effective_from": {"$lte": _as_of_int(as_of)}},
                {"effective_to": {"$gt": _as_of_int(as_of)}},
            ]
        },
    )
    return [_to_clause(doc, score) for doc, score in hits]


_PUNCT_MAP = str.maketrans(
    {
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
        "\u2012": "-",  # figure dash
        "\u2013": "-",  # en dash
        "\u2014": "-",  # em dash
        "\u2212": "-",  # minus sign
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2026": "...",
        "\u200b": "",  # zero-width space
    }
)


def normalize(text: str) -> str:
    """Case/whitespace/typography-insensitive text for quote matching.

    Models often emit non-breaking hyphens or curly quotes when copying a
    clause; those are the same characters to a reader, so fold them before
    the substring check. Words and numbers must still match exactly.
    """
    text = unicodedata.normalize("NFKC", text).translate(_PUNCT_MAP)
    return " ".join(text.split()).casefold()


def verify_citation(citation: Citation, retrieved: Sequence[RetrievedClause]) -> bool:
    """True iff the quote is a real, long-enough substring of a retrieved clause."""
    quote = normalize(citation.quote)
    if len(quote) < MIN_QUOTE_CHARS:
        return False
    return any(
        clause.clause_id == citation.clause_id and quote in normalize(clause.text)
        for clause in retrieved
    )


def main() -> None:
    question = "How many days do I have to return an item?"

    for as_of in ("2026-11-28", "2026-12-05"):
        clauses = search_policy(question, as_of)
        print(f"\nQ: {question!r}  as_of={as_of}")
        for clause in clauses:
            print(f"  {clause.chunk_id:18} dist={clause.distance:.4f}  {clause.text[:56]}")

    old = search_policy(question, "2026-11-28")
    top = old[0]
    print(f"\ncitation checks against {top.chunk_id}:")
    real_quote = "You may return most items within 14 days of delivery."
    bad_quote = "You may return most items within 30 days of delivery."
    short_quote = "within 14 days"
    not_retrieved = Citation(
        clause_id="L-3",
        quote="Points expire 12 months after they are credited.",
    )
    print("  real quote      ->", verify_citation(Citation(top.clause_id, real_quote), old))
    print("  invented number ->", verify_citation(Citation(top.clause_id, bad_quote), old))
    print("  too short       ->", verify_citation(Citation(top.clause_id, short_quote), old))
    print("  not retrieved   ->", verify_citation(not_retrieved, old))


if __name__ == "__main__":
    main()
