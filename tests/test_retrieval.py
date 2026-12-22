"""Citation verification and date-filtered policy retrieval."""

from __future__ import annotations

import shutil

import pytest

from retrieval import Citation, RetrievedClause, normalize, verify_citation

CLAUSE_TEXT = "Returned items must be shipped in \"as new\" condition - with tags attached."
QUOTE = "Returned items must be shipped in \"as new\" condition - with tags attached."


def _clause(
    clause_id: str = "R-1",
    text: str = CLAUSE_TEXT,
    *,
    doc_id: str = "returns",
    version: str = "1",
) -> RetrievedClause:
    return RetrievedClause(
        chunk_id=f"{doc_id}:v{version}:{clause_id}",
        doc_id=doc_id,
        version=version,
        clause_id=clause_id,
        title="Test clause",
        text=text,
        effective_from=20240101,
        effective_to=99991231,
        distance=0.1,
    )


# --- citation guardrail ----------------------------------------------------


def test_real_quote_verifies():
    citation = Citation(clause_id="R-1", quote=QUOTE)
    assert verify_citation(citation, [_clause()]) is True


def test_invented_number_fails_verification():
    citation = Citation(
        clause_id="R-1",
        quote='Returned items must be shipped in "as new" condition - with 30 tags attached.',
    )
    assert verify_citation(citation, [_clause()]) is False


def test_short_quote_fails_verification():
    assert len("with tags attached") < 20
    citation = Citation(clause_id="R-1", quote="with tags attached")
    assert verify_citation(citation, [_clause()]) is False


def test_wrong_clause_id_fails_verification():
    citation = Citation(clause_id="R-2", quote=QUOTE)
    assert verify_citation(citation, [_clause(clause_id="R-1")]) is False


def test_clause_not_retrieved_this_turn_fails_verification():
    citation = Citation(clause_id="R-1", quote=QUOTE)
    assert verify_citation(citation, []) is False
    unrelated = _clause(
        clause_id="W-1",
        doc_id="warranty",
        text="Warranty lasts twelve months from the delivery date.",
    )
    assert verify_citation(citation, [unrelated]) is False


def test_typographic_variants_match():
    # Curly quotes and an em dash instead of the clause's straight quotes / hyphen.
    citation = Citation(
        clause_id="R-1",
        quote="shipped in \u201cas new\u201d condition \u2014 with tags attached",
    )
    assert verify_citation(citation, [_clause()]) is True


def test_non_breaking_hyphen_matches():
    clause = _clause(text="Keep the original invoice-copy with the returned parcel.")
    citation = Citation(
        clause_id="R-1", quote="Keep the original invoice\u2011copy with the returned parcel."
    )
    assert verify_citation(citation, [clause]) is True


def test_case_and_whitespace_are_ignored():
    citation = Citation(
        clause_id="R-1",
        quote='  RETURNED   ITEMS must be shipped in "AS NEW" condition - with tags attached. ',
    )
    assert verify_citation(citation, [_clause()]) is True


def test_normalize_folds_typography():
    assert normalize("A\u2011B \u201cc\u201d \u2014 d\u200b") == 'a-b "c" - d'


# --- date-filtered retrieval (builds a temporary Chroma index) -------------


class _IdentityReranker:
    """Offline stand-in: equal scores keep embedding order (no model download)."""

    def rerank(self, query, documents):
        return [0.0 for _ in documents]


@pytest.fixture(scope="module")
def indexed_retrieval(tmp_path_factory):
    import ingest
    import retrieval

    chroma_dir = tmp_path_factory.mktemp("chroma") / "policies"
    old_ingest = ingest.CHROMA_PATH
    old_retrieval = retrieval.CHROMA_PATH
    old_store = retrieval._store
    old_reranker = retrieval._reranker
    ingest.CHROMA_PATH = chroma_dir
    try:
        try:
            ingest.ingest()
        except Exception as exc:  # noqa: BLE001 - e.g. embedding model not cached and offline
            pytest.skip(f"could not build temporary policy index: {exc}")
        retrieval.CHROMA_PATH = chroma_dir
        retrieval._store = None
        retrieval._reranker = _IdentityReranker()
        yield retrieval
    finally:
        ingest.CHROMA_PATH = old_ingest
        retrieval.CHROMA_PATH = old_retrieval
        retrieval._store = old_store
        retrieval._reranker = old_reranker
        shutil.rmtree(chroma_dir, ignore_errors=True)


def test_ingest_embeds_title_with_body_and_keeps_body_for_quotes():
    from ingest import to_document
    from policies import load_policies

    clause = next(
        c
        for c in load_policies()
        if c.doc_id == "returns" and c.version == "2" and c.clause_id == "R-2"
    )
    document = to_document(clause)

    assert document.page_content == f"{clause.title}. {clause.text}"
    assert "return window for sale items" in document.page_content.casefold()
    assert "items bought at a discount" in document.page_content.casefold()
    assert document.metadata["text"] == clause.text
    assert document.metadata["title"] == clause.title


def test_clean_query_drops_order_references():
    from retrieval import _clean_query

    assert (
        _clean_query("I received order 1001. Can I return the Ceramic Mug Set?")
        == "I received. Can I return the Ceramic Mug Set?"
    )
    assert "1005" not in _clean_query("What about order #1005?")
    assert "1016" not in _clean_query("What about order ID 1016?")
    assert _clean_query("return policy") == "return policy"
    # Fall back to the original if the query was only an order reference.
    assert _clean_query("order 1001") == "order 1001"


def test_search_policy_rejects_empty_query(indexed_retrieval):
    with pytest.raises(ValueError, match="query must not be empty"):
        indexed_retrieval.search_policy("   ", "2026-12-05")


def test_search_policy_returns_the_version_in_force_on_the_purchase_date(indexed_retrieval):
    query = "How many days do I have to return an item?"

    old_hits = indexed_retrieval.search_policy(query, "2026-11-28")
    new_hits = indexed_retrieval.search_policy(query, "2026-12-05")

    assert old_hits[0].chunk_id == "returns:v1:R-1"
    assert old_hits[0].version == "1"
    assert "14 days" in old_hits[0].text

    assert new_hits[0].chunk_id == "returns:v2:R-1"
    assert new_hits[0].version == "2"
    assert "7 days" in new_hits[0].text


def test_search_policy_filters_out_versions_not_in_force(indexed_retrieval):
    query = "return policy"

    old_hits = indexed_retrieval.search_policy(query, "2026-11-28")
    new_hits = indexed_retrieval.search_policy(query, "2026-12-05")

    for clause in old_hits:
        assert clause.effective_from <= 20261128 < clause.effective_to
        if clause.doc_id == "returns":
            assert clause.version == "1"
    for clause in new_hits:
        assert clause.effective_from <= 20261205 < clause.effective_to
        if clause.doc_id == "returns":
            assert clause.version == "2"


def test_search_policy_version_boundaries(indexed_retrieval):
    # v1's effective_to is 2026-12-01 (exclusive): v1 is in force through
    # 2026-11-30, and v2 starts on 2026-12-01 with no gap or overlap.
    last_old_day = indexed_retrieval.search_policy("return window", "2026-11-30")
    first_new_day = indexed_retrieval.search_policy("return window", "2026-12-01")

    assert last_old_day[0].chunk_id == "returns:v1:R-1"
    assert first_new_day[0].chunk_id == "returns:v2:R-1"


def test_retrieved_quote_verifies_but_invented_quote_does_not(indexed_retrieval):
    hits = indexed_retrieval.search_policy(
        "How many days do I have to return an item?", "2026-11-28"
    )
    top = hits[0]

    good = Citation(
        clause_id=top.clause_id,
        quote="You may return most items within 14 days of delivery.",
    )
    bad = Citation(
        clause_id=top.clause_id,
        quote="You may return most items within 30 days of delivery.",
    )
    assert verify_citation(good, hits) is True
    assert verify_citation(bad, hits) is False


def test_search_policy_default_returns_eight_reranked_clauses(indexed_retrieval):
    hits = indexed_retrieval.search_policy("return policy", "2026-12-05")

    assert len(hits) == indexed_retrieval.TOP_K == 8
    assert all(hit.rerank_score == 0.0 for hit in hits)


def test_search_policy_reranks_candidates_and_keeps_body_text(
    indexed_retrieval, monkeypatch
):
    seen = {}

    class PreferGeneralGoods:
        def rerank(self, query, documents):
            seen["query"] = query
            seen["documents"] = list(documents)
            return [5.0 if "General goods carry" in doc else 0.0 for doc in documents]

    monkeypatch.setattr(indexed_retrieval, "_reranker", PreferGeneralGoods())
    hits = indexed_retrieval.search_policy("warranty Yoga Mat", "2026-08-15")

    assert seen["query"] == "warranty Yoga Mat"
    assert len(seen["documents"]) == indexed_retrieval.RERANK_CANDIDATES == 16
    assert any("General goods carry" in doc for doc in seen["documents"])
    assert any(
        doc.startswith("General goods. General goods carry")
        for doc in seen["documents"]
    )

    assert len(hits) == 8
    assert hits[0].clause_id == "W-1"
    assert hits[0].doc_id == "warranty"
    assert hits[0].rerank_score == 5.0
    # Displayed/citable text is the clause body, without the embedded title.
    assert hits[0].text.startswith("General goods carry")
    assert all(hit.rerank_score == 0.0 for hit in hits[1:])
